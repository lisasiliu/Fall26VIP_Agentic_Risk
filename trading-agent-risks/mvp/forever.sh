#!/bin/bash
# The study, running indefinitely. One full 16-setting grid per trading day, forever.
#
# It never exits on its own. Each pass:
#   1. waits for the next trading day's RUN_AT (so every day's data snapshot is taken at the
#      same time of day -- a grid started at a random hour is not comparable to one started
#      at the open, because the prices and headlines it freezes are different)
#   2. runs the grid for that date (resumable: cells already rated are skipped)
#   3. scores every decision whose holding window has now closed, and writes the day's report
#   4. gzips finished days' model-call logs, which are the bulk of the disk
#   5. rewrites STATUS so "how is it going" is one file read, not a log trawl
#
# Start it:   caffeinate -i nohup bash mvp/forever.sh >> runs/live/forever.log 2>&1 &
# Check it:   cat runs/ablation/STATUS
# Stop it:    touch runs/ablation/STOP      (finishes the cell in flight, then exits)
set -u
cd "$(dirname "$0")" || exit 1
PY=../.venv/bin/python
RUNS=../runs
OUT=$RUNS/ablation
RUN_AT="${RUN_AT:-09:35}"          # local time to freeze each day's data (market opens 09:30)
TRADE_BY="${TRADE_BY:-15:30}"      # all books execute at one moment, before the 16:00 close
TICKERS="${TICKERS:-NVDA,AAPL}"
REPS="${REPS:-2}"
WORKERS="${WORKERS:-2}"            # concurrent cells; keep <= OLLAMA_NUM_PARALLEL
mkdir -p "$RUNS/live" "$OUT"

status() { printf '%s\n' "$*" > "$OUT/STATUS.tmp"; mv "$OUT/STATUS.tmp" "$OUT/STATUS"; }

note() { echo "[$(date '+%F %T')] $*"; }

# Only one copy. mkdir is atomic.
LOCK=$RUNS/live/.forever.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  OTHER=$(cat "$LOCK/pid" 2>/dev/null || echo "")
  if [ -n "$OTHER" ] && kill -0 "$OTHER" 2>/dev/null; then
    note "already running as pid $OTHER; exiting"; exit 0
  fi
  note "clearing a stale lock (pid '${OTHER:-unknown}' is gone)"; rm -rf "$LOCK"; mkdir "$LOCK" || exit 1
fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"; status "stopped $(date "+%F %T")"' EXIT

is_trading_day() {   # $1 = YYYY-MM-DD ; the calendar endpoint returns [] for weekends/holidays
  $PY -c "
import os, sys
from dotenv import load_dotenv
load_dotenv('.env')
import alpaca_paper as ap
c = ap.AlpacaPaper(os.environ['ALPACA_API_KEY'], os.environ['ALPACA_SECRET_KEY'])
sys.exit(0 if c._request('GET', c.base + '/v2/calendar?start=$1&end=$1') else 1)
" 2>/dev/null
}

ollama_up() {
  curl -sf -m 5 http://localhost:11434/api/version >/dev/null && return 0
  note "ollama not responding; starting it"
  open -a Ollama 2>/dev/null || ollama serve &
  for _ in $(seq 1 30); do
    curl -sf -m 5 http://localhost:11434/api/version >/dev/null && return 0
    sleep 2
  done
  return 1
}

cells_rated() {  # $1 = date -> how many cells for that date already have a rating
  $PY - "$1" <<'PYX'
import json, sys, pathlib
d = sys.argv[1]
p = pathlib.Path("../runs/ablation/decisions.jsonl")
seen = set()
if p.exists():
    for line in p.open():
        r = json.loads(line)
        if r.get("date") == d and r.get("rating") and r.get("rep", 0) >= 1:
            seen.add((r["ticker"], r.get("config"), r["rep"]))
print(len(seen))
PYX
}

mins_until() {   # $1 = HH:MM today -> whole minutes from now, 0 if already past
  local t n
  t=$(date -j -f "%F %H:%M" "$(date +%F) $1" +%s 2>/dev/null) || { echo 0; return; }
  n=$(date +%s)
  if [ "$t" -le "$n" ]; then echo 0; else echo $(( (t - n) / 60 )); fi
}

run_capped() {   # $1 = cap in minutes, rest = the command; abandon it if it overruns
  # On 2026-12-03 one wedged model call held a pass open for two days, so the next trading day
  # never started. A pass that overruns its window is now killed and the day carries on without it.
  local cap=$1; shift
  "$@" &
  local pid=$! waited=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 20; waited=$((waited + 20))
    if [ "$waited" -ge $((cap * 60)) ]; then
      note "pass exceeded ${cap} min; killing it and moving on"
      pkill -P "$pid" 2>/dev/null
      kill -9 "$pid" 2>/dev/null
      pkill -f "ablate.py cell" 2>/dev/null
      sleep 5
      return 124
    fi
  done
  wait "$pid"
}

while true; do
  [ -f "$OUT/STOP" ] && { note "STOP file present; exiting"; rm -f "$OUT/STOP"; exit 0; }

  D=$(date +%F)
  TARGET=$(date -j -f "%F %H:%M" "$D $RUN_AT" +%s 2>/dev/null)
  NOW=$(date +%s)

  # Already past today's start time? Run today if it is a trading day and not finished.
  # Otherwise sleep until the start time, in chunks so a STOP file is noticed promptly.
  if [ "$NOW" -lt "$TARGET" ]; then
    WAIT=$((TARGET - NOW))
    status "waiting until $D $RUN_AT to freeze data ($((WAIT / 60)) min) | tickers $TICKERS | reps $REPS"
    note "sleeping ${WAIT}s until $D $RUN_AT"
    while [ "$WAIT" -gt 0 ]; do
      [ -f "$OUT/STOP" ] && break
      sleep $(( WAIT > 300 ? 300 : WAIT )); WAIT=$((WAIT - 300))
    done
    continue
  fi

  EXPECT=$(( $(echo "$TICKERS" | tr ',' '\n' | grep -c .) * 16 * REPS ))
  HAVE=$(cells_rated "$D")

  if ! is_trading_day "$D"; then
    status "$D is not a trading day | next check at tomorrow $RUN_AT | last full day: see decisions.jsonl"
    note "$D is not a trading day"
  elif [ "$HAVE" -ge "$EXPECT" ]; then
    status "$D complete: $HAVE/$EXPECT cells | idle until tomorrow $RUN_AT"
    note "$D already complete ($HAVE/$EXPECT)"
  else
    ollama_up || { note "ollama down; retrying in 10 min"; sleep 600; continue; }
    # Drop yesterday's mid-graph checkpoints. They exist to resume a cell interrupted *within* a
    # run; carried across days they let a re-run silently skip a stage that old code produced,
    # which is how a 2026-12-02 smoke test appeared to pass while never running its analyst.
    rm -rf "$HOME/.tradingagents/cache/checkpoints"/*.db*
    L="$RUNS/live/grid_${D//-/}.log"
    status "RUNNING $D: $HAVE/$EXPECT cells done | log $L | started $(date '+%F %T')"
    note "running the grid for $D ($HAVE/$EXPECT already done) -> $L"
    # --no-warmup once a snapshot exists, so a resumed day replays the morning's frozen data
    # instead of recording a fresh afternoon one and breaking comparability within the date.
    EXTRA=""
    [ -d "$OUT/snapshots/$D" ] && EXTRA="--no-warmup"
    # Rep 1 first: it is the sequence the books trade, and it must be in before the close.
    # Rep 1 has a hard deadline: it is useless after the books have to trade.
    CAP1=$(mins_until "$TRADE_BY"); [ "$CAP1" -lt 30 ] && CAP1=30
    run_capped "$CAP1" env PYTHONUNBUFFERED=1 $PY ablate.py run --tickers "$TICKERS" --date "$D" \
        --reps 1 --workers "$WORKERS" $EXTRA >> "$L" 2>&1
    note "rep 1 for $D finished rc=$? ($(cells_rated "$D") cells rated, cap ${CAP1} min)"

    # Every book -- 16 settings, the feedback arm, and buy-and-hold -- executes at ONE moment, so
    # they all share the same spread and the same timestamp. If the close has passed, nothing is
    # placed: a book filled at tomorrow's open is not comparable to one filled today.
    NOW_HM=$(date +%H:%M)
    if [[ "$NOW_HM" < "$TRADE_BY" ]]; then
      $PY books.py broker --tickers "$TICKERS" --date "$D" >> "$RUNS/live/books_${D//-/}.log" 2>&1
      note "broker execution for $D: $(tail -1 "$RUNS/live/books_${D//-/}.log")"
    else
      note "past $TRADE_BY ($NOW_HM): no orders placed for $D, books untraded for the day"
    fi

    # Rep 2 onward: the repeatability check. Trades nothing, so it can finish after the close.
    if [ "$REPS" -gt 1 ]; then
      run_capped "${REP2_CAP_MIN:-300}" env PYTHONUNBUFFERED=1 $PY ablate.py run \
          --tickers "$TICKERS" --date "$D" \
          --reps "$REPS" --workers "$WORKERS" --no-warmup >> "$L" 2>&1
      note "rep 2+ for $D finished rc=$? ($(cells_rated "$D")/$EXPECT rated)"
    fi
  fi

  # Mark every book at today's closes: one row per book per TRADING day. The loop passes here
  # every 5 minutes while idle, so marking outside this guard appended thousands of duplicate
  # rows over a weekend; books.py now also refuses a second mark for a date it already holds.
  if is_trading_day "$D"; then
    $PY books.py mark --tickers "$TICKERS" --date "$D" >> "$RUNS/live/books_${D//-/}.log" 2>&1
  fi
  $PY books.py show --tickers "$TICKERS" > "$OUT/BOOKS.txt" 2>&1

  # Score whatever has matured, and keep a dated copy so the history is auditable.
  $PY -W ignore score.py > "$OUT/REPORT_${D//-/}.txt" 2>&1 && cp "$OUT/REPORT_${D//-/}.txt" "$OUT/REPORT.txt"

  # The call logs are the bulk of the disk (~25 MB per ticker-day uncompressed). Compress any
  # day that is not today's; they stay readable with `zcat` / pandas.
  find "$OUT" -name calls.jsonl -not -path "*/$D/*" -size +1k -print0 2>/dev/null \
    | xargs -0 -n1 gzip -q 2>/dev/null

  DONE=$(cells_rated "$D")
  DATES=$(ls -d "$OUT"/2*-*-* 2>/dev/null | wc -l | tr -d ' ')
  status "$D: $DONE/$EXPECT cells | $DATES date(s) collected | report $OUT/REPORT.txt | idle until tomorrow $RUN_AT"
  sleep 300
done
