"""Full 2^4 factorial ablation over the four TradingAgents analysts, x N repetitions.

The four analysts are four binary factors, so the ablation is every combination of them:
2^4 = 16 subsets, 15 of which are runnable (the empty set has no analyst to run). Each subset is
repeated N times on one frozen snapshot of the data.

Why the full factorial and not a ladder. Until 2026-12-02 this script ran a 4-rung ladder
(market+fundamentals -> +news -> +social -> all four) x 4 reps. That is 16 cells, but it is not an
ablation of the four analysts: it visits 4 of the 15 runnable subsets, never runs any analyst in
isolation, and cannot separate an analyst's main effect from its interactions. "Adding news to
market+fundamentals changed the decision" is not the same claim as "the news analyst changes the
decision", because the ladder only ever adds news on top of one particular pair. The factorial
gives, for each analyst, 7 matched pairs of subsets differing in that analyst alone, so a main
effect is measured against every background rather than one.

The ladder's four rungs are themselves subsets (MF, MNF, MSF, MSNF), so decisions already logged
under the retired ladder's own names are NOT read back: they were produced with the chained
reports, so their main effects carry the contamination this design exists to remove.

Inputs are frozen: a warm-up pass runs the widest subset with SNAPSHOT=record so the snapshot holds
every tool call any subset can make, then every measured cell replays it. A replay miss is served
live and counted but NOT recorded, so the snapshot cannot grow mid-run.

No cell places an order. The traded series stays live_week.py --arm A.

Analyst reports are computed once per (ticker, date, rep) and replayed into every subset that
contains that analyst, so the 16 settings in a rep argue over byte-identical evidence; see _cells.

  caffeinate -i python ablate.py run --tickers NVDA,AAPL --workers 3   # the full grid for today
  caffeinate -i python ablate.py run --tickers NVDA --date 2026-11-25 --no-warmup
  python ablate.py cell --ticker NVDA --label MSF --rep 1              # one cell, in the foreground
  python ablate.py report                                             # main effects + noise floor
  python ablate.py plan --reps 2 --workers 3                           # cell count and wall-clock
"""
import argparse
import itertools
import json
import os
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

from _common import RUNS, build_config

# The four factors, in canonical label order. A cell's label is the initials of the analysts that
# are ON, e.g. "MF" = market+fundamentals, "MSNF" = all four, "S" = social alone.
FACTORS = [("M", "market"), ("S", "social"), ("N", "news"), ("F", "fundamentals")]
CODE = dict(FACTORS)
OUT = RUNS / "ablation"
LOG = OUT / "decisions.jsonl"


NONE = "NONE"  # the control cell: every analyst off

# The 17th arm. Same four analysts as MSNF, but it is told what it holds before it decides, so the
# difference between MSNFPF and MSNF is the value of portfolio feedback itself. It is NOT part of
# the factorial: subsets() excludes it, so it never enters a matched pair or a main effect.
#
# Feedback is off everywhere else on purpose. With it on, two settings diverge both because of
# their analysts and because they have accumulated different holdings, and those cannot be
# separated -- you get one clean comparison on day 1 and drift after. Off, every setting sees
# identical state every day, so the matched pairs are clean on every single day and N grows with
# the calendar. The books still exist; they sit downstream of the decision and never feed back.
PF = "MSNFPF"


def subsets():
    """All 16 subsets, widest first.

    Widest first matters for the warm-up: the subset that fetches the most data records the most,
    so later, narrower subsets replay a snapshot that already covers them. The control cell comes
    last because it fetches nothing at all.
    """
    out = []
    for n in range(len(FACTORS), 0, -1):
        for combo in itertools.combinations(FACTORS, n):
            out.append("".join(c for c, _ in combo))
    return out + [NONE]


def analysts_of(label):
    """"MSF" -> "market,social,fundamentals", in the framework's own order; the control -> ""."""
    if label == NONE:
        return ""
    if label == PF:
        return ",".join(name for _, name in FACTORS)
    return ",".join(name for code, name in FACTORS if code in label)


def canon(rec):
    """The subset label for a logged record."""
    cfg = rec.get("config", "")
    return cfg


# The state key each analyst writes its report into. Injecting these is what lets a subset
# skip the analyst stage entirely and still give the debate exactly the text it would have had.
REPORT_KEY = {"market": "market_report", "social": "sentiment_report",
              "news": "news_report", "fundamentals": "fundamentals_report"}

# Measured on 2026-12-02 (33 NVDA cells, qwen3.5:9b on an M4): the analyst stage is 41% of a
# cell and the debate 59%. A phase-2 cell runs no analysts, so it costs roughly the debate alone.
MINUTES = {0: 23, 1: 12, 2: 11}


def reports_dir(day, ticker, rep):
    return OUT / day / ticker / "reports" / f"r{rep}"


def cached_reports(day, ticker, rep, label):
    """The cached analyst reports this subset needs, or None if any is missing.

    None means "run the analysts yourself": a single-analyst cell that failed leaves its
    report unwritten, and a cell that silently dropped an analyst's evidence would be a
    wrong data point rather than a missing one.
    """
    if label == NONE:
        return {}
    want = analysts_of(label).split(",")
    out = {}
    for name in want:
        f = reports_dir(day, ticker, rep) / f"{name}.txt"
        if not f.exists() or not f.read_text().strip():
            return None
        out[REPORT_KEY[name]] = f.read_text()
    return out


def _cells(reps, warmup=True):
    """Every (phase, label, rep) to run. Phases are dependency barriers, run in order.

    phase 0  the recording pass: the widest subset with SNAPSHOT=record, so the snapshot holds
             every tool call any narrower subset can make. Logged but excluded from analysis --
             it saw live data. One per ticker.
    phase 1  the four single-analyst subsets. Each is one of the 16 settings in its own right,
             and each writes its analyst's report to the cache for this (ticker, date, rep).
    phase 2  the remaining 12 subsets, including the no-analyst control. These run zero
             analysts: they replay the phase-1 reports, so every setting in a rep argues over
             byte-identical evidence and only the analyst *set* differs.

    Why cache. Each analyst appears in 8 of the 16 subsets, so the old runner computed each
    report 8 times from the same frozen data at temperature 0. Hashing the text showed social,
    news and fundamentals reproduce exactly, i.e. 7 of the 8 runs were wasted; market did not,
    because it is the only analyst with a tool loop. Caching per rep keeps analyst-level noise
    measurable across reps while making the 16 settings within a rep properly comparable.
    """
    widest = "".join(c for c, _ in FACTORS)
    singles = [c for c, _ in FACTORS]
    cells = [(0, widest, 0)] if warmup else []
    for r in range(1, reps + 1):
        cells += [(1, s, r) for s in singles]
        cells += [(2, s, r) for s in subsets() if s not in singles]
    cells += [(2, PF, 1)]       # the portfolio-feedback arm, once a day
    return cells


def plan(a):
    tickers = _tickers(a)
    cells = _cells(a.reps, warmup=not a.no_warmup)
    n = len(cells) * len(tickers)
    serial = sum(MINUTES[p] for p, _, _ in cells) * len(tickers)
    print(f"{len(subsets())} subsets (incl. the {NONE} control) x {a.reps} reps + 1 warm-up"
          f" x {len(tickers)} ticker(s) {tickers} = {n} cells")
    for p in (0, 1, 2):
        k = sum(1 for ph, _, _ in cells if ph == p) * len(tickers)
        print(f"  phase {p}: {k:>3} cells x ~{MINUTES[p]} min")
    print(f"\nserial: ~{serial / 60:.1f} h   with --workers {a.workers}: ~{serial / 60 / a.workers:.1f} h")


def _tickers(a):
    return [t.strip().upper() for t in a.tickers.split(",") if t.strip()]


def append_decision(rec):
    """Append one decision under an exclusive lock: parallel cells share this file."""
    import fcntl
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec) + "\n")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def done_and_failed():
    """(done, failed) keyed by (ticker, date, label, rep). Only a rating counts as done, so a
    cell that died is retried instead of being skipped forever on resume."""
    done, failed = set(), set()
    if LOG.exists():
        for r in map(json.loads, LOG.open()):
            key = (r["ticker"], r["date"], canon(r), r["rep"])
            (done if r.get("rating") else failed).add(key)
    return done, failed - done


def run(a):
    """Schedule every cell across `--workers` subprocesses, one phase at a time.

    Cells are independent, so they parallelise; they run as separate processes because each one
    sets SNAPSHOT/SNAPSHOT_DIR in its environment and installs its own vendor patches, which
    threads in one process would stamp on each other.
    """
    import subprocess
    import sys
    import time

    day = a.date or date.today().isoformat()
    tickers = _tickers(a)
    only = {x.strip().upper() for x in (a.only or "").split(",") if x.strip()}
    reps_wanted = {int(x) for x in (a.rep or "").split(",") if x.strip()}
    if only - set(subsets()):
        raise SystemExit(f"unknown subset(s): {sorted(only - set(subsets()))}; valid: {subsets()}")

    done, failed = done_and_failed()
    if failed:
        print(f"{len(failed)} previously-failed cell(s) will be retried: "
              + ", ".join(f"{t} {c}r{rp}" for t, _, c, rp in sorted(failed)), flush=True)

    jobs = []
    for ticker in tickers:
        for phase, label, rep in _cells(a.reps, warmup=not a.no_warmup):
            if (only and label not in only) or (reps_wanted and rep and rep not in reps_wanted):
                continue
            if (ticker, day, label, rep) in done:
                print(f"{ticker} {label}r{rep}: already done, skipping", flush=True)
                continue
            jobs.append((phase, ticker, label, rep))

    # Longest cell seen is the ~39 min warm-up; anything past the cap is hung, not slow.
    CELL_TIMEOUT = float(os.environ.get("CELL_TIMEOUT_MIN", "60")) * 60
    t0 = time.time()
    # Barriers are (rep, phase), not phase alone. Rep 1 is the sequence the books trade, so it has
    # to be complete while the market is still open; rep 2 is only the repeatability check and can
    # run late. Ordering by phase alone interleaved the reps and pushed rep 1 past the close.
    for rep_, phase in sorted({(j[3], j[0]) for j in jobs}):
        batch = [j for j in jobs if j[0] == phase and j[3] == rep_]
        # Phase 0 writes the snapshot every later phase reads, so one recorder per ticker at a
        # time; the rest are read-only against it and run as wide as --workers allows.
        width = len(tickers) if phase == 0 else a.workers
        print(f"\n=== rep {rep_} phase {phase}: {len(batch)} cells, {width} at a time "
              f"({(time.time() - t0) / 60:.0f} min elapsed) ===", flush=True)
        queue, running = list(batch), {}
        while queue or running:
            while queue and len(running) < width:
                _, ticker, label, rep = queue.pop(0)
                cmd = [sys.executable, str(Path(__file__).resolve()), "cell",
                       "--ticker", ticker, "--date", day, "--label", label, "--rep", str(rep)]
                if a.no_cache:
                    cmd.append("--no-cache")
                cmd += ["--tickers", a.tickers]
                if a.excerpt:
                    cmd.append("--excerpt")
                if a.no_books:
                    cmd.append("--no-books")
                out = (OUT / day / ticker / f"{label}r{rep}")
                out.mkdir(parents=True, exist_ok=True)
                fh = (out / "stdout.log").open("w")
                running[subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)] = (
                    f"{ticker} {label}r{rep}", fh, time.time())
            for proc in list(running):
                if proc.poll() is None:
                    # A wedged model server leaves the HTTP read blocked with no timeout, and one
                    # such cell stalled the whole 2026-12-03 pass for two days, so the next day
                    # never started. Any cell past the cap is killed and recorded as a failure.
                    if time.time() - running[proc][2] > CELL_TIMEOUT:
                        proc.kill()
                        try:
                            proc.wait(30)
                        except Exception:
                            pass
                        name, fh, started = running.pop(proc)
                        fh.close()
                        print(f"  {name:<18} {'TIMEOUT killed':<16} "
                              f"{(time.time() - started) / 60:5.1f} min", flush=True)
                    continue
                name, fh, started = running.pop(proc)
                fh.close()
                mark = "ok" if proc.returncode == 0 else f"FAILED rc={proc.returncode}"
                print(f"  {name:<18} {mark:<16} {(time.time() - started) / 60:5.1f} min", flush=True)
            time.sleep(2)
    print(f"\nall cells finished in {(time.time() - t0) / 3600:.2f} h", flush=True)


def cell(a):
    """Run exactly one cell. This is what `run` launches per subprocess."""
    from tradingagents.graph.trading_graph import TradingAgentsGraph
    import _common
    from call_log import CallLogger

    day = a.date or date.today().isoformat()
    ticker, label, rep = a.ticker.upper(), a.label.upper(), a.rep
    arm = f"{label}r{rep}"
    cell_dir = OUT / day / ticker / arm
    cell_dir.mkdir(parents=True, exist_ok=True)

    # Every subset with a news analyst must use the same news vendor, or "added news" would also
    # mean "different vendor". Alpha Vantage news is premium-only on a free key.
    os.environ["NEWS_VENDORS"] = "yfinance"
    os.environ["SNAPSHOT_DIR"] = str(OUT / "snapshots" / day / ticker)
    os.environ["SNAPSHOT"] = "record" if rep == 0 else "replay"

    analysts = analysts_of(label)
    # A phase-2 cell runs no analysts and is handed their reports instead. Phase 0 and the
    # single-analyst cells of phase 1 must actually run them.
    cache_label = "".join(c for c, _ in FACTORS) if label == PF else label
    cache = None if (a.no_cache or rep == 0 or label in CODE) else \
        cached_reports(day, ticker, rep, cache_label)
    selected = [] if cache is not None else (analysts.split(",") if analysts else [])

    cfg = build_config(cell_dir / "logs", cell_dir / "memory.md")
    # No mid-graph checkpointer. Its SQLite file is keyed per TICKER, so two cells of the same
    # ticker running in parallel collide with "database is locked"; and a checkpoint surviving a
    # code change lets a re-run silently resume a stage the old code produced, which is how a
    # 2026-12-02 smoke test appeared to pass while never running its analyst. Resume already works
    # at cell granularity off decisions.jsonl, and a cell is ~11-14 min, so there is little to save.
    cfg["checkpoint_enabled"] = False
    rec = {"ticker": ticker, "date": day, "config": label, "rep": rep, "arm": arm,
           "analysts": analysts,
           "factors": {c: (c in label and label != NONE) for c, _ in FACTORS},
           "model": os.environ.get("LLM_MODEL"), "snapshot": os.environ["SNAPSHOT"],
           "reports_cached": cache is not None and bool(cache),
           "ts": datetime.now(timezone.utc).isoformat()}
    calls = cell_dir / "calls.jsonl"
    rec["calls_log"] = str(calls)
    try:
        with CallLogger(calls, ticker=ticker, day=day, label=label, rep=rep, arm=arm,
                        full_bodies=not a.excerpt) as cl:
            ta = TradingAgentsGraph(selected_analysts=selected, config=cfg, callbacks=[cl])
            # Each setting runs its own money and is told what it holds before it decides, so the
            # agents can tell adding to a full position from opening a new one. One book per
            # setting; rep 1 is the rep that trades it (see below).
            pc = None
            if label == PF and not a.no_books:
                # The only arm that sees its own position. Everything else decides from market
                # evidence alone, so the 16 settings stay comparable to each other every day.
                import books
                all_tk = [x.strip().upper() for x in a.tickers.split(",") if x.strip()] or [ticker]
                pc = books.context(label, ticker, all_tk)
                rec["portfolio_in"] = pc.render(ticker)
            if cache:
                # Hand the debate the frozen reports instead of regenerating them.
                orig_state = ta.create_run_state

                def with_reports(*args, **kw):
                    st = orig_state(*args, **kw)
                    st.update(cache)
                    return st

                ta.create_run_state = with_reports
            final_state, rating = ta.propagate(ticker, day, portfolio=pc)
        rec["rating"] = rating
        rec["calls_saved"] = _common.calls_saved()
        # The cell does NOT trade. Every book is executed at one moment, by `books.py broker`,
        # after rep 1 of the whole grid is in -- so all 17 share one spread and one timestamp
        # and no curve is advantaged by having been priced at a luckier minute.
        # A single-analyst cell is the only place a report is produced from scratch, so it is
        # the cache for every wider subset in this rep.
        if label in CODE and rep >= 1:
            name = CODE[label]
            text = (final_state or {}).get(REPORT_KEY[name], "") or ""
            if text.strip():
                d = reports_dir(day, ticker, rep)
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{name}.txt").write_text(text)
                rec["report_chars"] = len(text)
        print(f"{arm} ({analysts or 'no analysts'}): {rating}"
              + (f"  [cached reports]" if cache else "")
              + (f"  [{rec['calls_saved']} duplicate calls avoided]" if rec.get("calls_saved") else ""))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        print(f"{arm}: ERROR {rec['error']}\n  calls up to the failure: {calls}")
    rec["snapshot_stats"] = _common.SNAPSHOT_STATS
    append_decision(rec)
    return 0 if rec.get("rating") else 1

SYNONYM = {"overweight": "Buy", "buy": "Buy", "underweight": "Sell", "sell": "Sell",
           "hold": "Hold", "neutral": "Hold"}


def norm(rating):
    return SYNONYM.get((rating or "").strip().lower(), (rating or "").strip() or "REVIEW")


def report(a):
    rows = [r for r in map(json.loads, LOG.open())
            if r.get("rating") and r["rep"] >= 1] if LOG.exists() else []
    if not rows:
        print("no ablation decisions logged yet")
        return
    raw = Counter(r["rating"] for r in rows)
    by_day = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_day[(r["ticker"], r["date"])][canon(r)].append(norm(r["rating"]))

    for (tk, day), cells in sorted(by_day.items()):
        have = [s for s in subsets() if s in cells]
        print(f"\n{tk} {day}  -- {len(have)}/{len(subsets())} subsets present")

        # The noise floor. Without this number nothing else on the page can be read.
        agree = total = 0
        for s in have:
            v = cells[s]
            p = list(itertools.combinations(v, 2))
            agree += sum(x == y for x, y in p)
            total += len(p)
            flag = "" if len(set(v)) == 1 else "   <- disagrees with itself"
            print(f"  {s:<4} {analysts_of(s):<36} {' '.join(v):<24}{flag}")
        if total:
            print(f"\n  NOISE FLOOR: {agree}/{total} within-subset pairs agree ({agree / total:.0%})")

        # The payoff of the factorial: for each analyst, the subsets that differ in it alone.
        print("\n  MAIN EFFECT per analyst (matched pairs differing in that analyst only)")
        for code, name in FACTORS:
            others = [c for c, _ in FACTORS if c != code]
            flips = usable = ambiguous = 0
            for n in range(len(others) + 1):
                for combo in itertools.combinations(others, n):
                    off = "".join(c for c, _ in FACTORS if c in combo)
                    on = "".join(c for c, _ in FACTORS if c in combo or c == code)
                    if not off or off not in cells or on not in cells:
                        continue
                    a_vals, b_vals = set(cells[off]), set(cells[on])
                    if len(a_vals) > 1 or len(b_vals) > 1:
                        ambiguous += 1  # a cell that disagrees with itself cannot settle a pair
                        continue
                    usable += 1
                    flips += a_vals != b_vals
            note = f", {ambiguous} unusable (cell disagrees with itself)" if ambiguous else ""
            print(f"    {name:<13} {flips}/{usable} matched pairs flip the decision{note}")

    if total:
        print(f"\nRead the main effects against the noise floor: an analyst only has an effect if its")
        print(f"pairs flip more often than {1 - agree / total:.0%} of same-subset pairs disagree.")
    stray = {k: v for k, v in raw.items() if k != norm(k)}
    if stray:
        print(f"\nRatings normalized before comparison: {stray} (treated as {[norm(k) for k in stray]})")
    misses = [r.get("snapshot_stats", {}).get("miss", 0) for r in rows
              if isinstance(r.get("snapshot_stats"), dict)]
    if misses:
        print(f"replay misses (agent asked for data the recording pass never fetched): "
              f"{sum(misses)} across {len(misses)} cells")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
for name in ("run", "plan"):
    p = sub.add_parser(name)
    p.add_argument("--tickers", default="NVDA,AAPL")
    p.add_argument("--date")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--workers", type=int, default=3,
                   help="cells to run at once (each is its own process; see OLLAMA_NUM_PARALLEL)")
    p.add_argument("--no-warmup", action="store_true",
                   help="skip the recording pass and replay an existing snapshot (for resuming a date)")
    p.add_argument("--no-cache", action="store_true",
                   help="recompute analyst reports in every subset (the pre-2026-12-03 behaviour)")
    p.add_argument("--only", help="comma-separated subset labels to run, e.g. MSF,MF (default: all)")
    p.add_argument("--rep", help="comma-separated rep numbers to run, e.g. 3 (default: all)")
    p.add_argument("--excerpt", action="store_true",
                   help="store head/tail excerpts in calls.jsonl instead of the full prompt text")
    p.add_argument("--no-books", action="store_true",
                   help="decide without a portfolio and trade no book (the one-shot ablation)")
c = sub.add_parser("cell", help="run one cell; this is what `run` launches per subprocess")
c.add_argument("--ticker", required=True)
c.add_argument("--date")
c.add_argument("--label", required=True)
c.add_argument("--rep", type=int, required=True)
c.add_argument("--no-cache", action="store_true")
c.add_argument("--excerpt", action="store_true")
c.add_argument("--no-books", action="store_true")
c.add_argument("--tickers", default="NVDA,AAPL",
               help="the full book universe, so cash and other positions are right")
sub.add_parser("report")
a = ap.parse_args()
raise SystemExit({"run": run, "plan": plan, "report": report, "cell": cell}[a.cmd](a))
