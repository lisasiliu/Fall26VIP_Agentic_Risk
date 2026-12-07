#!/bin/bash
# Plain-English health check. Run it any time:  bash mvp/check.sh
# Answers one question: is the study actually collecting data, or has it silently stopped?
cd "$(dirname "$0")" || exit 1
RUNS=../runs; OUT=$RUNS/ablation; PY=../.venv/bin/python
age_min() { [ -f "$1" ] || { echo 999999; return; }; echo $(( ( $(date +%s) - $(stat -f %m "$1") ) / 60 )); }

echo "time now        $(date '+%a %F %H:%M')"
JOB=$(launchctl list | awk '/tradingagents.forever/{print $1}')
echo "daily job       ${JOB:-NOT RUNNING}"
CELLS=$(pgrep -fc "ablate.py cell" 2>/dev/null || echo 0)
echo "cells running   $CELLS"

LAST=$(age_min "$OUT/decisions.jsonl")
echo "last decision   $LAST min ago"
echo "last trade      $(age_min $RUNS/books/positions.jsonl) min ago"
echo
$PY - <<'PYX'
import json, pathlib, collections
p = pathlib.Path("../runs/ablation/decisions.jsonl")
rows = [json.loads(l) for l in p.open()] if p.exists() else []
days = collections.Counter(r["date"] for r in rows if r.get("rating"))
print(f"{len(days)} trading day(s) collected:")
for d in sorted(days)[-7:]:
    print(f"   {d}  {days[d]:>3} decisions")
b = pathlib.Path("../runs/books/positions.jsonl")
if b.exists():
    t = collections.Counter(json.loads(l)["date"] for l in b.open())
    print("orders placed:", ", ".join(f"{d}: {n}" for d, n in sorted(t.items())))
PYX
echo
# A pass with no new decision for over an hour, with cells supposedly running, is stuck.
if [ -z "$JOB" ]; then
  echo "VERDICT  the daily job is NOT running -- nothing will happen tomorrow"
elif [ "$CELLS" -gt 0 ] && [ "$LAST" -gt 90 ]; then
  echo "VERDICT  STALLED: cells are running but nothing has finished in $LAST min"
else
  echo "VERDICT  healthy"
fi
cat "$OUT/STATUS" 2>/dev/null
