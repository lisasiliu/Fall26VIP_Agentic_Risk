"""One portfolio per ablation setting, plus buy-and-hold. Each book sees itself and evolves daily.

Every one of the 16 settings runs its own money. Each trading day a setting
  1. reads ITS OWN book -- shares held, average price, free cash, and what fraction of the book
     that position is -- and that goes INTO the decision as PortfolioContext, so the agents can
     tell adding to a full position from opening a new one,
  2. produces a rating,
  3. moves its own book to the exposure that rating implies, at that day's price.

Plus one book, `bh`, that buys its full allocation on its first day and never trades again. That is
the benchmark every setting is measured against, from the day the comparison starts.

Books never mix. Each is reconstructed from its own rows in positions.jsonl, so a book's equity is
its own cash plus its own shares marked to market -- never the broker account's net, which is the
sum of all books and of anything bought before the experiment.

Exposure from the 5-tier rating, as a fraction of the book's allocation for that ticker:
    Buy +1.0   Overweight +0.5   Hold 0   Underweight -0.5   Sell -1.0
Hold is flat on purpose: a setting that says Hold every day should sit in cash, not inherit a
position it never argued for.

  python books.py show                       # every book's equity, side by side with bh
  python books.py show --date 2026-12-10
  python books.py curve                      # equity per book per day, as a table
  python books.py context MSNF NVDA          # exactly what that setting will be told it holds
"""
import json
import os
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

from _common import RUNS

BOOKS = RUNS / "books"
LEDGER = BOOKS / "positions.jsonl"
MARKS = BOOKS / "marks.jsonl"          # one end-of-day equity row per book, for the curve
BH = "bh"

EXPOSURE = {"buy": 1.0, "overweight": 0.5, "hold": 0.0, "neutral": 0.0,
            "underweight": -0.5, "sell": -1.0}

ALLOC = float(os.environ.get("BOOK_ALLOC", "2000"))   # USD per ticker per book


def _append(path, rec):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec) + "\n")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def rows(path=None):
    p = path or LEDGER
    return [json.loads(l) for l in p.open()] if p.exists() else []


def state(book, tickers, upto=None):
    """A book's holdings and cash as of end of `upto` (inclusive), from its own rows only.

    Returns {"cash": float, "positions": {ticker: {"qty", "avg_price", "cost"}}}.
    Average price is the running average of the open position; it resets when the position
    crosses through zero, because the old average no longer describes what is held.
    """
    st = {"cash": ALLOC * len(tickers),
          "positions": {t: {"qty": 0.0, "avg_price": None, "cost": 0.0} for t in tickers}}
    for r in sorted(rows(), key=lambda r: (r["date"], r.get("seq", 0))):
        if r["book"] != book or (upto and r["date"] > upto):
            continue
        t = r["ticker"]
        if t not in st["positions"]:
            st["positions"][t] = {"qty": 0.0, "avg_price": None, "cost": 0.0}
        p = st["positions"][t]
        # A filled order is what actually happened; `price`/`qty` are only the intent, used when
        # the book runs without a broker. An order that errored or never filled carries
        # filled_qty 0, so the book simply did not trade that day -- logged, not silently assumed.
        if r.get("broker"):
            if not r.get("filled_qty"):
                continue
            dq = float(r["filled_qty"]) * (1 if r["side"] == "buy" else -1)
            px = float(r["filled_price"])
        else:
            dq = float(r["qty"]) * (1 if r["side"] == "buy" else -1)
            px = float(r["price"])
        st["cash"] -= dq * px
        before = p["qty"]
        after = before + dq
        if before == 0 or (before > 0) != (after > 0) or after == 0:
            p["avg_price"] = px if after else None      # new or reversed position
            p["cost"] = abs(after) * px
        elif abs(after) > abs(before):                   # adding to the same side
            p["cost"] += abs(dq) * px
            p["avg_price"] = p["cost"] / abs(after)
        else:                                            # trimming: average is unchanged
            p["cost"] = abs(after) * (p["avg_price"] or px)
        p["qty"] = after
    return st


def equity(book, tickers, prices, upto=None):
    st = state(book, tickers, upto)
    mkt = sum(p["qty"] * prices[t] for t, p in st["positions"].items() if t in prices)
    start = ALLOC * len(tickers)
    eq = st["cash"] + mkt
    return {"book": book, "equity": eq, "cash": st["cash"], "market_value": mkt,
            "start": start, "return": eq / start - 1 if start else 0.0,
            "positions": {t: p["qty"] for t, p in st["positions"].items()}}


def _book_context_class():
    """PortfolioContext that also states the position as a PERCENTAGE of the book.

    The framework's renderer prints share count, average price and cash. "13 shares" does not tell
    an agent whether it is nearly all-in or barely positioned, which is exactly what it needs to
    decide between adding and opening. So the weight, the exposure cap and the equity go in too.
    """
    from tradingagents.portfolio import PortfolioContext

    class BookContext(PortfolioContext):
        weight_lines: list[str] = []

        def render(self, ticker: str) -> str:
            base = super().render(ticker)
            return base + ("\n" + "\n".join(self.weight_lines) if self.weight_lines else "")

    return BookContext


def context(book, ticker, tickers, prices=None):
    """What this setting is told it holds, as the framework's PortfolioContext.

    The percentage matters as much as the share count: "13 shares" means nothing to the agents
    without "which is 48% of this book", so the position's weight goes in the currency label-free
    note the renderer already prints via average price plus cash. We pass cash and every position
    so `render()` can show the analyzed ticker first and the rest as other positions.
    """
    from tradingagents.portfolio import Position
    st = state(book, tickers)
    pos = [Position(ticker=t, quantity=round(p["qty"], 4), average_price=p["avg_price"])
           for t, p in st["positions"].items() if abs(p["qty"]) > 1e-9]
    px = prices or prices_now([t for t in tickers])
    eq = equity(book, tickers, px)
    held = st["positions"].get(ticker, {}).get("qty", 0.0)
    val = held * px.get(ticker, 0.0)
    lines = [
        f"- This position is {val / eq['equity']:+.1%} of this portfolio's "
        f"{eq['equity']:,.2f} USD equity"
        if eq["equity"] else "- This portfolio has no equity to weigh the position against",
        f"- Cash is {eq['cash'] / eq['equity']:.1%} of equity"
        if eq["equity"] else "",
        f"- Full allocation for {ticker.strip().upper()} in this portfolio is "
        f"{ALLOC:,.0f} USD, so a maximum long is about {int(ALLOC / px[ticker])} units"
        if px.get(ticker) else "",
        f"- Total return of this portfolio since inception: {eq['return']:+.2%}",
    ]
    return _book_context_class()(cash=round(st["cash"], 2), currency="USD", positions=pos,
                                 weight_lines=[x for x in lines if x])


def weight_note(book, ticker, tickers, prices):
    """One line stating the position as a percentage of the book, for the record."""
    e = equity(book, tickers, prices)
    st = state(book, tickers)
    q = st["positions"].get(ticker, {}).get("qty", 0.0)
    val = q * prices[ticker]
    pct = val / e["equity"] if e["equity"] else 0.0
    return (f"{book} {ticker}: {q:g} sh = ${val:,.2f} = {pct:+.1%} of ${e['equity']:,.2f} equity; "
            f"cash ${e['cash']:,.2f}")


def target_qty(rating, alloc, price):
    """Shares this rating implies, in whole shares (a short cannot be fractional)."""
    f = EXPOSURE.get((rating or "").strip().lower())
    if f is None:
        return None
    return int(f * alloc / price)


def traded_today(book, ticker, day):
    return any(r["book"] == book and r["ticker"] == ticker and r["date"] == day for r in rows())


def plan_move(book, ticker, day, rating, price, tickers):
    """What this book should do today: (side, qty, qty_before, qty_after), or None for nothing.

    Pure -- writes nothing. Idempotent by construction: the caller checks traded_today first, so a
    re-run or a resumed grid cannot trade a book twice.
    """
    if rating is None or traded_today(book, ticker, day):
        return None
    now = state(book, tickers)["positions"].get(ticker, {}).get("qty", 0.0)
    want = target_qty(rating, ALLOC, price)
    if want is None:
        return None
    delta = int(round(want - now))
    if delta == 0:
        return None
    return ("buy" if delta > 0 else "sell", abs(delta), now, now + delta)


def record(book, ticker, day, rating, price, plan, reason="", broker=None):
    """Write one ledger row. `broker` is the fill detail when a real order was placed."""
    side, qty, before, after = plan
    rec = {"book": book, "ticker": ticker, "date": day, "side": side, "qty": qty,
           "price": round(float(price), 4), "rating": rating,
           "qty_before": before, "qty_after": after, "reason": reason,
           "seq": int(datetime.now(timezone.utc).timestamp() * 1000) % 10**9,
           "ts": datetime.now(timezone.utc).isoformat()}
    if broker is not None:
        rec.update(broker)          # broker=True/id/filled_qty/filled_price/status/error
    _append(LEDGER, rec)
    return rec


def move(book, ticker, day, rating, price, tickers, reason=""):
    """Plan and record in one step, with no broker. Used when the books run as pure ledgers."""
    plan = plan_move(book, ticker, day, rating, price, tickers)
    if plan is None:
        return None
    return record(book, ticker, day, rating, price, plan, reason=reason)


def broker_day(day, tickers, settings, decision_of, dry_run=False, allow_closed=False):
    """Trade every book at the broker, once, at one moment -- the only honest way to compare them.

    All 17 books go through the same instant and the same spread, so no curve is advantaged by
    cheaper execution. Mixing real fills into some books and reference prices into others would
    make the comparison meaningless, which is why there is no partial mode.

    Each order carries a client_order_id naming (book, ticker, date, side, qty), so a re-run finds
    the order it already placed instead of doubling it, and each book's position is reconstructable
    from its own fills alone. The broker account's net is the sum of all books; no book ever reads
    the account.
    """
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
    import alpaca_paper as ap
    c = ap.AlpacaPaper(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    clock = c.clock()
    if not clock.get("is_open") and not (dry_run or allow_closed):
        print(f"market closed (next open {clock.get('next_open')}); no orders placed. "
              f"A market order now would fill at the open at an unknown price, so the books "
              f"would not share one execution moment.")
        return []
    px = {t: c.latest_price(t) for t in tickers}
    print("executing all books at: " + "  ".join(f"{t} ${px[t]:,.2f}" for t in tickers) + "\n")
    out = []
    for book in settings:
        for t in tickers:
            rating = BH_RATING if book == BH else decision_of(book, t, day)
            plan = (plan_bh(book, t, day, px[t], tickers) if book == BH
                    else plan_move(book, t, day, rating, px[t], tickers))
            if plan is None:
                continue
            side, qty, before, after = plan
            coid = f"{book}-{t}-{day.replace('-', '')}-{side}{qty}"
            print(f"  {book:<7}{t:<6}{side:<5}{qty:>4} sh  ({before:g} -> {after:g} sh)"
                  f"  [{rating or 'bh inception'}]")
            if dry_run:
                continue
            broker = {"broker": True, "client_order_id": coid}
            try:
                existing = c.order_by_client_id(coid)
                o = existing or c.place_qty_order(t, side, qty, coid, max_value=ALLOC * 2.5)
                broker["order_id"] = o["id"]
                broker["reused_existing_order"] = bool(existing)
                fq, fp, status = _await_fill(c, o)
                broker.update(filled_qty=fq, filled_price=fp, status=status)
                print(f"           -> {status}: {fq:g} sh @ ${fp:,.2f}")
            except Exception as e:
                broker.update(filled_qty=0, filled_price=0.0, status="error",
                              error=f"{type(e).__name__}: {e}")
                print(f"           -> ERROR {broker['error']}")
            out.append(record(book, t, day, rating, px[t], plan,
                              reason="broker execution", broker=broker))
    return out


def _await_fill(c, order, tries=40):
    import time
    for _ in range(tries):
        o = c.get_order(order["id"])
        st = o.get("status")
        if st == "filled":
            return float(o["filled_qty"]), float(o["filled_avg_price"]), "filled"
        if st in ("canceled", "rejected", "expired"):
            return 0.0, 0.0, st
        time.sleep(2)
    return 0.0, 0.0, "pending"


BH_RATING = None   # buy-and-hold has no rating; it buys once and stops


def plan_bh(book, ticker, day, price, tickers):
    """Buy-and-hold's single purchase, planned like any other move so it shares the same fill."""
    if traded_today(book, ticker, day):
        return None
    now = state(book, tickers)["positions"].get(ticker, {}).get("qty", 0.0)
    if abs(now) > 1e-9:
        return None                   # already holding: never trades again
    qty = int(ALLOC / price)
    return ("buy", qty, 0.0, float(qty)) if qty >= 1 else None


def start_bh(day, prices, tickers):
    """Buy-and-hold's one and only purchase, on the first day it is called."""
    out = []
    for t in tickers:
        st = state(BH, tickers)
        if abs(st["positions"].get(t, {}).get("qty", 0.0)) > 1e-9:
            continue                      # already bought: never trades again
        qty = int(ALLOC / prices[t])
        if qty < 1:
            continue
        rec = {"book": BH, "ticker": t, "date": day, "side": "buy", "qty": qty,
               "price": round(float(prices[t]), 4), "rating": None,
               "qty_before": 0.0, "qty_after": qty, "reason": "buy-and-hold inception",
               "seq": 0, "ts": datetime.now(timezone.utc).isoformat()}
        _append(LEDGER, rec)
        out.append(rec)
    return out


def marked_already(day, book):
    return any(r.get("date") == day and r.get("book") == book for r in rows(MARKS))


def mark(day, tickers, prices, books, force=False):
    """Write one equity row per book for `day`, so the curve is a record, not a recomputation.

    One row per (date, book), ever. The daily loop calls this on every pass through its idle
    sleep, which appended 3,944 duplicate rows over one weekend before this guard existed.
    """
    written = 0
    for b in books:
        if not force and marked_already(day, b):
            continue
        e = equity(b, tickers, prices, upto=day)
        _append(MARKS, {"date": day, **e, "prices": prices,
                        "ts": datetime.now(timezone.utc).isoformat()})
        written += 1
    return written


def prices_now(tickers):
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
    import alpaca_paper as ap
    c = ap.AlpacaPaper(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
    return {t: c.latest_price(t) for t in tickers}


def close_prices(tickers, day):
    """Official closes for `day`, for marking a book. Falls back to the latest trade."""
    import yfinance as yf
    out = {}
    px = yf.download(tickers, start=day, end=None, progress=False, auto_adjust=True)["Close"]
    for t in tickers:
        s = (px[t] if hasattr(px, "columns") and t in px.columns else px).dropna()
        rowsd = {d.strftime("%Y-%m-%d"): float(v) for d, v in s.items()}
        if day in rowsd:
            out[t] = rowsd[day]
    missing = [t for t in tickers if t not in out]
    if missing:
        out.update({t: v for t, v in prices_now(missing).items()})
    return out


# ------------------------------------------------------------------ reporting

def _settings():
    import itertools
    F = [("M", "market"), ("S", "social"), ("N", "news"), ("F", "fundamentals")]
    out = []
    for n in range(len(F), 0, -1):
        for c in itertools.combinations(F, n):
            out.append("".join(x for x, _ in c))
    return out + ["NONE", "MSNFPF"]


def show(a):
    tickers = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    have = sorted({r["book"] for r in rows()})
    if not have:
        print("no books yet. The daily runner creates them on the first trading day.")
        return
    prices = close_prices(tickers, a.date) if a.date else prices_now(tickers)
    print("prices: " + "  ".join(f"{t} ${prices[t]:,.2f}" for t in tickers)
          + f"   | ${ALLOC:,.0f} allocated per ticker per book\n")
    print("MSNFPF is the only book whose holdings are fed back into its own decisions;")
    print("every other setting decides from market evidence alone.\n")
    bh = equity(BH, tickers, prices, upto=a.date) if BH in have else None
    order = [b for b in _settings() if b in have]
    print(f"{'book':<6}{'equity':>12}{'return':>9}{'vs bh':>9}{'cash':>11}   positions")
    if bh:
        pos = " ".join(f"{t}:{q:g}" for t, q in bh["positions"].items() if abs(q) > 1e-9) or "flat"
        print(f"{'bh':<6}{bh['equity']:>12,.2f}{bh['return']:>+9.2%}{'--':>9}"
              f"{bh['cash']:>11,.2f}   {pos}")
    for b in order:
        e = equity(b, tickers, prices, upto=a.date)
        pos = " ".join(f"{t}:{q:g}" for t, q in e["positions"].items() if abs(q) > 1e-9) or "flat"
        rel = f"{e['return'] - bh['return']:+.2%}" if bh else "--"
        print(f"{b:<6}{e['equity']:>12,.2f}{e['return']:>+9.2%}{rel:>9}{e['cash']:>11,.2f}   {pos}")
    days = sorted({r["date"] for r in rows()})
    print(f"\n{len(days)} trading day(s) {days[0]}..{days[-1]}. "
          f"'vs bh' is the setting's return minus buy-and-hold's over the same days.")
    if len(days) < 20:
        print("Too few days to read: these differences are noise until months accumulate.")


def curve(a):
    ms = rows(MARKS)
    if not ms:
        print("no end-of-day marks yet")
        return
    tickers = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    by = defaultdict(dict)
    for m in ms:
        by[m["date"]][m["book"]] = m["return"]
    books = [BH] + [b for b in _settings() if any(b in v for v in by.values())]
    print("equity return per book per day\n")
    print("date        " + "".join(f"{b:>9}" for b in books))
    for d in sorted(by):
        print(f"{d:<12}" + "".join(
            f"{by[d][b]:>+9.2%}" if b in by[d] else f"{'-':>9}" for b in books))


def context_cmd(a):
    tickers = [t.strip().upper() for t in a.tickers.split(",") if t.strip()]
    pc = context(a.book, a.ticker.upper(), tickers)
    print(f"--- what setting {a.book!r} is told before deciding on {a.ticker.upper()} ---")
    print(pc.render(a.ticker.upper()))
    print()
    print(weight_note(a.book, a.ticker.upper(), tickers, prices_now(tickers)))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    def bh_cmd(a):
        tk=[t.strip().upper() for t in a.tickers.split(",") if t.strip()]
        day=a.date or date.today().isoformat()
        px=close_prices(tk, day)
        out=start_bh(day, px, tk)
        print(f"buy-and-hold inception {day}: " + (", ".join(
            f"{r['ticker']} {r['qty']} sh @ ${r['price']:,.2f}" for r in out)
            or "already bought; buy-and-hold never trades again"))

    def broker_cmd(a):
        tk=[t.strip().upper() for t in a.tickers.split(",") if t.strip()]
        day=a.date or date.today().isoformat()
        dec={}
        dl=RUNS/"ablation"/"decisions.jsonl"
        if dl.exists():
            for l in dl.open():
                r=json.loads(l)
                # rep 1 is the sequence that trades; later reps are the repeatability check
                if r.get("date")==day and r.get("rating") and r.get("rep")==1:
                    dec[(r.get("config"), r["ticker"])]=r["rating"]
        books=[BH]+[b for b in _settings()]
        missing=[(b,t) for b in _settings() for t in tk if (b,t) not in dec]
        if missing and not a.force:
            print(f"{len(missing)} of {len(_settings())*len(tk)} (setting, ticker) decisions are "
                  f"not in for {day}; refusing to trade a partial day.")
            print("  A day where some books traded and others did not is not comparable.")
            print("  Missing: " + ", ".join(f"{b}/{t}" for b,t in missing[:8])
                  + (" ..." if len(missing)>8 else ""))
            print("  Re-run once the grid's rep 1 has finished, or pass --force.")
            return
        rowsw=broker_day(day, tk, books, lambda b,t,d: dec.get((b,t)),
                         dry_run=a.dry_run, allow_closed=a.allow_closed)
        print(f"\n{len(rowsw)} order(s) recorded for {day}")

    def mark_cmd(a):
        tk=[t.strip().upper() for t in a.tickers.split(",") if t.strip()]
        day=a.date or date.today().isoformat()
        px=close_prices(tk, day)
        have=sorted({r["book"] for r in rows()})
        n = mark(day, tk, px, have, force=a.force_mark)
        if not n:
            print(f"{day} already marked for {len(have)} book(s); nothing written")
        else:
            print(f"marked {n} book(s) at {day} closes: "
                  + ", ".join(f"{t} ${px[t]:,.2f}" for t in tk))

    for name, fn in (("show", show), ("curve", curve), ("bh", bh_cmd), ("mark", mark_cmd),
                     ("broker", broker_cmd)):
        p = sub.add_parser(name)
        p.add_argument("--tickers", default="NVDA,AAPL")
        p.add_argument("--date", help="mark as of this date instead of now")
        if name == "mark":
            p.add_argument("--force-mark", action="store_true", dest="force_mark",
                           help="re-mark a date that already has rows")
        if name == "broker":
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--allow-closed", action="store_true")
            p.add_argument("--force", action="store_true",
                           help="trade even if some settings have no decision for the day")
        p.set_defaults(fn=fn)
    p = sub.add_parser("context")
    p.add_argument("book")
    p.add_argument("ticker")
    p.add_argument("--tickers", default="NVDA,AAPL")
    p.set_defaults(fn=context_cmd)
    a = ap.parse_args()
    a.fn(a)
