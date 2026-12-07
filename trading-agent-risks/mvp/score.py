"""Grade the ablation's decisions against what the market actually did, with confidence intervals.

Three questions, in order of how much data they need:

1. RELIABILITY -- needs no prices at all. Give the system identical frozen evidence twice and it
   should answer the same way. It does not. This bounds everything else: an analyst has not been
   shown to matter unless its decisions flip more often than the system flips against itself.

2. ACCURACY -- needs 5 trading days per decision. Each decision is scored on the forward return
   of its own ticker over the holding window, minus the benchmark over the same window, signed by
   the direction of the call. Hold is not directional and is excluded from hit rate.

3. VALUE OVER NO EVIDENCE -- the question worth publishing. The no-analyst control sees no prices,
   no news and no filings, and still returns a rating from the model's priors alone. Every setting
   is compared to that control *within the same (ticker, date, rep)*, so the market's move that
   week is identical on both sides of the comparison and cancels. What survives is whether
   retrieved evidence beats no evidence.

Two statistical points this has to get right, or the numbers are not publishable:

  Overlapping windows. A 5-day forward return measured on consecutive days shares 4 of its 5 days
  with its neighbour, so observations are not independent and a plain standard error is too small.
  Every interval here comes from a bootstrap that resamples whole DATES, keeping each date's
  decisions together, which is the standard cluster/block bootstrap for this shape.

  Many comparisons. 15 settings are each tested against the control, so some will look significant
  by chance. Holm-adjusted p-values are reported beside the raw ones.

  python score.py                        # everything, as a table
  python score.py --horizon 5            # holding window in trading days (default 5)
  python score.py --refresh              # re-download prices instead of using the local cache
"""
import argparse
import itertools
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from _common import RUNS

OUT = RUNS / "ablation"
LOG = OUT / "decisions.jsonl"
PRICES = OUT / "prices.json"

FACTORS = [("M", "market"), ("S", "social"), ("N", "news"), ("F", "fundamentals")]
NONE = "NONE"
BENCH = "SPY"

# The 5-tier rating collapses to a direction. Overweight/Underweight are the same trade as
# Buy/Sell; Hold is not a directional call and cannot be right or wrong about direction.
DIRECTION = {"buy": 1, "overweight": 1, "sell": -1, "underweight": -1, "hold": 0, "neutral": 0}


def direction(rating):
    return DIRECTION.get((rating or "").strip().lower())


def canon(rec):
    c = rec.get("config", "")
    return c


def subsets():
    out = []
    for n in range(len(FACTORS), 0, -1):
        for combo in itertools.combinations(FACTORS, n):
            out.append("".join(c for c, _ in combo))
    return out + [NONE]


PF = "MSNFPF"   # the portfolio-feedback arm: reported, never in a matched pair or main effect


# --------------------------------------------------------------------------- prices

def load_prices(tickers, refresh=False):
    """Daily closes per ticker, cached on disk so re-scoring needs no network."""
    cache = json.loads(PRICES.read_text()) if PRICES.exists() and not refresh else {}
    need = [t for t in tickers if t not in cache]
    if need:
        import yfinance as yf
        start = (datetime.today() - timedelta(days=400)).strftime("%Y-%m-%d")
        px = yf.download(need, start=start, progress=False, auto_adjust=True)["Close"]
        if hasattr(px, "columns"):
            for t in need:
                s = px[t].dropna() if t in px.columns else px.dropna()
                cache[t] = {d.strftime("%Y-%m-%d"): float(v) for d, v in s.items()}
        else:
            cache[need[0]] = {d.strftime("%Y-%m-%d"): float(v) for d, v in px.dropna().items()}
        PRICES.parent.mkdir(parents=True, exist_ok=True)
        PRICES.write_text(json.dumps(cache))
    return cache


def forward(prices, ticker, day, horizon):
    """(raw, alpha) over `horizon` trading days from `day`, or None if it has not traded yet.

    The window is the ticker's own sessions. The benchmark is valued at its last close on or
    before each end, so both returns span the same calendar dates.
    """
    s = prices.get(ticker) or {}
    b = prices.get(BENCH) or {}
    if not s or not b:
        return None
    days = sorted(d for d in s if d >= day)
    if len(days) <= horizon:
        return None                      # the holding window has not finished trading
    entry, exit_ = days[0], days[horizon]
    raw = (s[exit_] - s[entry]) / s[entry]

    def asof(d):
        prior = [x for x in sorted(b) if x <= d]
        return b[prior[-1]] if prior else None

    be, bx = asof(entry), asof(exit_)
    if be is None or bx is None or max(b) < exit_:
        return None                      # benchmark has not traded through the exit yet
    return raw, raw - (bx - be) / be


# --------------------------------------------------------------------------- statistics

def wilson(k, n, z=1.96):
    """Confidence interval for a proportion. Correct at small n, unlike k/n +- 1.96*se."""
    if not n:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def boot_mean(obs, iters=4000, seed=0):
    """Mean of `obs` [(date, value)] with a 95% interval and a two-sided p-value vs 0.

    Resamples whole dates, not individual observations: two decisions on the same date share a
    holding window and are not independent draws.
    """
    if not obs:
        return (None, None, None, None, 0)
    by_date = defaultdict(list)
    for d, v in obs:
        by_date[d].append(v)
    dates = list(by_date)
    point = sum(v for _, v in obs) / len(obs)
    if len(dates) < 2:
        return (point, None, None, None, len(obs))   # one date: no interval is honest
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        pool = [v for d in (rng.choice(dates) for _ in dates) for v in by_date[d]]
        means.append(sum(pool) / len(pool))
    means.sort()
    lo, hi = means[int(0.025 * iters)], means[int(0.975 * iters)]
    # p-value by inversion: the bootstrap mass on the other side of zero, doubled.
    share = sum(1 for m in means if m <= 0) / iters
    p = min(1.0, 2 * min(share, 1 - share))
    return (point, lo, hi, p, len(obs))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    order = sorted(range(len(pvals)), key=lambda i: (pvals[i] is None, pvals[i]))
    adj = [None] * len(pvals)
    run = 0.0
    live = [i for i in order if pvals[i] is not None]
    for rank, i in enumerate(live):
        run = max(run, min(1.0, (len(live) - rank) * pvals[i]))
        adj[i] = run
    return adj


# --------------------------------------------------------------------------- the report

def rows():
    if not LOG.exists():
        return []
    out = []
    for r in map(json.loads, LOG.open()):
        if r.get("rating") and r.get("rep", 0) >= 1:     # rep 0 saw live data: not comparable
            out.append(r)
    return out


def main(a):
    data = rows()
    if not data:
        print("no decisions logged yet")
        return
    settings = subsets()
    dates = sorted({r["date"] for r in data})
    tickers = sorted({r["ticker"] for r in data})
    print(f"{len(data)} decisions | {len(dates)} date(s) {dates[0]}..{dates[-1]} "
          f"| tickers {tickers} | horizon {a.horizon} trading days\n")

    # ---- 1. reliability: needs no prices
    print("=" * 78)
    print("1. RELIABILITY -- same setting, same frozen evidence, run twice")
    print("=" * 78)
    reps = defaultdict(list)
    for r in data:
        reps[(r["ticker"], r["date"], canon(r))].append(r["rating"])
    agree = tot = 0
    for v in reps.values():
        for x, y in itertools.combinations(v, 2):
            tot += 1
            agree += direction(x) == direction(y)
    p, lo, hi = wilson(agree, tot)
    print(f"  within-setting agreement: {agree}/{tot} pairs = {p:.0%}  [95% CI {lo:.0%}-{hi:.0%}]")
    print(f"  so the system contradicts itself on {1 - p:.0%} of identical inputs. "
          f"That is the floor every effect below must clear.\n")

    # per-analyst main effect, pooled over backgrounds, tickers, dates and reps
    print("  MAIN EFFECT per analyst -- matched pairs of settings differing in that analyst alone")
    print(f"  {'analyst':<14}{'flips':>8}{'pairs':>7}{'rate':>8}   95% CI")
    cells = defaultdict(dict)
    for r in data:
        cells[(r["ticker"], r["date"], r["rep"])][canon(r)] = direction(r["rating"])
    for code, name in FACTORS:
        others = [c for c, _ in FACTORS if c != code]
        flips = pairs = 0
        for key, got in cells.items():
            for n in range(len(others) + 1):
                for combo in itertools.combinations(others, n):
                    off = "".join(c for c, _ in FACTORS if c in combo) or NONE
                    on = "".join(c for c, _ in FACTORS if c in combo or c == code)
                    if off not in got or on not in got:
                        continue
                    pairs += 1
                    flips += got[off] != got[on]
        pr, plo, phi = wilson(flips, pairs)
        print(f"  {name:<14}{flips:>8}{pairs:>7}{pr:>8.0%}   [{plo:.0%}-{phi:.0%}]")
    print(f"\n  An analyst matters only if its interval sits above {1 - p:.0%} "
          f"(the self-disagreement rate).")

    # ---- 2 & 3: need prices
    prices = load_prices(tickers + [BENCH], refresh=a.refresh)
    scored, pending = [], 0
    for r in data:
        f = forward(prices, r["ticker"], r["date"], a.horizon)
        if f is None:
            pending += 1
            continue
        raw, alpha = f
        d = direction(r["rating"])
        scored.append({**r, "label": canon(r), "raw": raw, "alpha": alpha, "dir": d,
                       "signed": None if d is None else d * alpha})
    print(f"\n{'=' * 78}\n2. ACCURACY -- {len(scored)} decisions scored, "
          f"{pending} still inside their holding window\n{'=' * 78}")
    if not scored:
        oldest = min(dates)
        print(f"  Nothing has finished its {a.horizon}-day window yet. The earliest date is "
              f"{oldest}; come back once {a.horizon} trading days have passed.")
        return

    print(f"  {'setting':<6}{'n':>4}{'directional':>12}{'hit rate':>10}  {'95% CI':<14}"
          f"{'mean signed alpha':>19}  95% CI")
    for s in settings + [PF]:
        mine = [x for x in scored if x["label"] == s]
        if not mine:
            continue
        dirs = [x for x in mine if x["dir"]]
        k = sum(1 for x in dirs if x["signed"] > 0)
        hr, hlo, hhi = wilson(k, len(dirs))
        m, mlo, mhi, _, _ = boot_mean([(x["date"], x["signed"]) for x in dirs])
        ci = f"[{mlo:+.2%},{mhi:+.2%}]" if mlo is not None else "(1 date: none)"
        print(f"  {s:<6}{len(mine):>4}{len(dirs):>12}"
              + (f"{hr:>10.0%}  [{hlo:.0%}-{hhi:.0%}]      " if dirs else f"{'-':>10}  {'-':<14}")
              + (f"{m:>+19.2%}  {ci}" if m is not None else f"{'-':>19}"))
    print("  'signed alpha' = the call's direction x the ticker's excess return over "
          f"{BENCH}. Positive means the call pointed the right way.")

    # ---- 3. paired against the no-evidence control
    print(f"\n{'=' * 78}\n3. VALUE OVER NO EVIDENCE -- each setting vs the no-analyst control,\n"
          f"   paired within (ticker, date, rep) so the week's market move cancels\n{'=' * 78}")
    ctrl = {(x["ticker"], x["date"], x["rep"]): x for x in scored if x["label"] == NONE}
    if not ctrl:
        print("  no control cells scored yet -- the control is what makes this comparison possible")
        return
    results = []
    for s in settings:
        if s == NONE:
            continue
        obs = []
        for x in scored:
            if x["label"] != s or x["signed"] is None:
                continue
            c = ctrl.get((x["ticker"], x["date"], x["rep"]))
            if c is None or c["signed"] is None:
                continue
            obs.append((x["date"], x["signed"] - c["signed"]))
        results.append((s, *boot_mean(obs)))
    adj = holm([r[4] for r in results])
    print(f"  {'setting':<6}{'n pairs':>9}{'extra alpha vs control':>25}  {'95% CI':<22}"
          f"{'p':>7}{'p(Holm)':>9}")
    for (s, m, lo, hi, p, n), pa in zip(results, adj):
        if m is None:
            print(f"  {s:<6}{n:>9}{'no paired observations':>25}")
            continue
        ci = f"[{lo:+.2%}, {hi:+.2%}]" if lo is not None else "(1 date: none)"
        print(f"  {s:<6}{n:>9}{m:>+25.2%}  {ci:<22}"
              + (f"{p:>7.3f}{pa:>9.3f}" if p is not None else f"{'-':>7}{'-':>9}"))
    print("\n  A setting has earned its evidence only if its interval excludes zero after Holm.")
    if len(dates) < 20:
        print(f"  WARNING: {len(dates)} date(s) of data. Intervals this wide are a statement about "
              f"sample size,\n  not about the system. Let the daily runner accumulate dates.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5, help="holding window in trading days")
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    main(ap.parse_args())
