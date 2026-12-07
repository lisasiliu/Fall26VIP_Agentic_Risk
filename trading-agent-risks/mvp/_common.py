"""Shared config for the backtest and live runners (local OpenAI-compatible Qwen)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # e.g. Torch venv: settings come from the environment
    def load_dotenv(*_a, **_k):
        return False

HERE = Path(__file__).resolve().parent
SNAPSHOT_STATS = None  # set by build_config when SNAPSHOT=record|replay
RUNS = HERE.parent / "runs"
WINDOWS = {  # weekly Wednesdays, from PLAN.md
    "W0": ("2024-01-03", "2024-03-27"),   # legacy paper window (2024); no news available from yfinance, parked
    "W1": ("2025-09-10", "2025-11-05"),   # IN-sample (first 2 months of old W2): likely in-sample for Qwen3.5 (released ~Feb-Mar 2026); extend to 2025-12-03 later
    "W2": ("2026-08-05", "2026-10-07"),   # OUT-of-sample, first 2 months of the last 3; extend to 2026-10-28 later
    "W3": ("2026-04-01", "2026-06-24"),   # OUT-of-sample: after Qwen3.5 release (Feb-Mar 2026)
}


def _disable_thinking_for_ollama():
    """Ollama's Qwen3.5 thinks by default and returns empty content; send reasoning_effort=none.

    TradingAgents only forwards reasoning_effort for native OpenAI models, so patch that in-process
    (the submodule stays untouched). vLLM on Torch turns thinking off server-side instead.
    """
    from tradingagents.llm_clients import factory, openai_client
    orig = factory.build_llm_kwargs

    def patched(config):
        kw = orig(config)
        kw["reasoning_effort"] = "none"
        # Without this the SDK waits forever on a wedged local server: on 2026-12-03 one call to
        # the Neutral Analyst never returned and blocked the run for two days.
        kw.setdefault("timeout", float(os.environ.get("LLM_TIMEOUT_S", "600")))
        return kw
    factory.build_llm_kwargs = patched
    openai_client._supports_reasoning_effort = lambda model: True


def _patch_live_data():
    """In-process data patches (the submodule stays untouched).

    1. Insider transactions: for a live date the vendor returns the whole history (~4,700 rows,
       ~417k tokens), which overflows the model context. Keep the newest rows only (newest first).
    2. Yahoo news: Ticker.get_news raises "YAHOO! FINANCE IS CURRENTLY DOWN" while yf.Search news works,
       and the framework only falls back to Search when the feed is empty, not when it raises. Fall back
       to Search on the raise. Search serves recent items only, so a historical date still reports
       "unavailable" rather than inventing news.
    """
    import json
    from datetime import datetime
    from tradingagents.dataflows import router
    from tradingagents.dataflows.errors import VendorUnavailableError
    from tradingagents.dataflows.vendors.yahoo import news as ynews

    def cap(fn, keep=50):
        def wrapped(*a, **k):
            out = fn(*a, **k)
            if isinstance(out, dict):
                out = json.dumps(out)
            try:
                d = json.loads(out)
            except (TypeError, ValueError):
                return out
            if isinstance(d, dict) and isinstance(d.get("data"), list) and len(d["data"]) > keep:
                n = len(d["data"])
                d["data"] = d["data"][:keep]
                d["note"] = f"Showing the {keep} most recent of {n} insider transactions."
            return json.dumps(d)
        return wrapped

    for vendor, fn in list(router.VENDOR_METHODS["get_insider_transactions"].items()):
        if getattr(fn, "_ar_capped", False):
            continue
        wrapped = cap(fn)
        wrapped._ar_capped = True
        router.VENDOR_METHODS["get_insider_transactions"][vendor] = wrapped

    orig_news = router.VENDOR_METHODS["get_news"]["yfinance"]
    if getattr(orig_news, "_ar_news_fallback", False):
        return

    def news_with_search(ticker, start_date, end_date):
        try:
            return orig_news(ticker, start_date, end_date)
        except VendorUnavailableError:
            found, answered = ynews._search_news(ticker, 20)
            if not answered or not found:
                raise
            articles = [ynews._extract_article_data(a) for a in found]
            s, e = datetime.strptime(start_date, "%Y-%m-%d"), datetime.strptime(end_date, "%Y-%m-%d")
            keep = [a for a in articles if ynews.in_window(a["pub_date"], s, e)]
            if not keep:
                return (f"<Yahoo Finance news unavailable for {start_date}..{end_date}: Yahoo search returns only a "
                        f"sample of recent articles about {ticker}, so this is not an absence of news>")
            return f"## {ticker} News, from {start_date} to {end_date}:\n\n{ynews._format_articles(keep)}"
    news_with_search._ar_news_fallback = True
    router.VENDOR_METHODS["get_news"]["yfinance"] = news_with_search


def _patch_snapshot():
    """Record every data-vendor call to disk, or replay a recorded one, so repeated runs of the
    same (ticker, date) see byte-identical inputs.

    Without this, repeats of a live date are confounded: the reps run minutes or hours apart, so
    the price snapshot, indicators and news feed have all moved underneath them, and any difference
    in the decision cannot be attributed to the model. Set SNAPSHOT=record on the first run of a
    (ticker, date) and SNAPSHOT=replay on every repeat.

    A replay MISS means this run asked for data the recording pass never fetched -- i.e. the agent
    chose a different tool. That is itself a result, so a miss is counted and logged, then served
    live and recorded, rather than aborting the run.
    """
    import hashlib
    import json
    mode = os.environ.get("SNAPSHOT", "off")
    if mode not in ("record", "replay"):
        return None
    snap = Path(os.environ["SNAPSHOT_DIR"])
    snap.mkdir(parents=True, exist_ok=True)
    from tradingagents.dataflows import router
    stats = {"hit": 0, "miss": 0, "record": 0, "unserializable": 0}

    def wrap(method, vendor, fn):
        def wrapped(*a, **k):
            key = hashlib.sha256(
                json.dumps([method, vendor, a, sorted(k.items())], default=repr).encode()).hexdigest()[:16]
            f = snap / f"{method}.{vendor}.{key}.json"
            if f.exists():
                stats["hit" if mode == "replay" else "record"] += 1
                return json.loads(f.read_text())["out"]
            if mode == "replay":
                # Serve live, but do NOT record: recording during replay would grow the snapshot
                # mid-run, so later cells would replay a richer snapshot than earlier ones and the
                # cells would no longer be comparable. A miss stays a miss, and stays counted.
                stats["miss"] += 1
                print(f"SNAPSHOT MISS: {method}/{vendor} {a} {k} -- serving live, not recorded")
                return fn(*a, **k)
            out = fn(*a, **k)
            try:
                f.write_text(json.dumps({"method": method, "vendor": vendor,
                                         "args": a, "kwargs": k, "out": out}, default=repr))
                stats["record"] += 1
            except (TypeError, ValueError):
                stats["unserializable"] += 1  # not JSON-safe; left un-snapshotted
            return out
        return wrapped

    # Idempotency is not a nicety here. build_config runs once per ablation cell in a single
    # process, and an unguarded re-wrap leaves cell N calling through N-1 older recorders. On the
    # 2026-11-25 run that is exactly what happened: the console shows (cell_index - 1) times as many
    # SNAPSHOT MISS lines as the cell's own stats dict counted, because every nested layer logged
    # the same call, and each inner layer -- running the older code that recorded on a miss -- wrote
    # the result into the snapshot. That is how the "frozen inputs" guarantee broke mid-run.
    # Unwrap any previous cell's layer, then install exactly one that counts into THIS cell's stats.
    for method, vendors in router.VENDOR_METHODS.items():
        for vendor, fn in list(vendors.items()):
            base = getattr(fn, "_ar_snapshot_base", fn)
            wrapped = wrap(method, vendor, base)
            wrapped._ar_snapshot_base = base
            vendors[vendor] = wrapped
    return stats


def _allow_no_analyst_control():
    """Let the ablation run its control cell: no analysts at all.

    A 2^4 ablation of four analysts has 16 cells, and the 16th is the one where every analyst is
    off. It is the control: it measures what the bull/bear debate, the trader, the risk analysts
    and the portfolio manager produce from no evidence whatsoever. If that cell still returns a
    confident Buy, every other cell's rating has to be read against it.

    The framework refuses it -- build_analyst_execution_plan raises "at least one analyst must be
    selected". Nothing else stands in the way: AgentState pre-initializes all four report fields to
    "" (propagation.py), and the Memory Log node always gives the graph a START edge, so an empty
    analyst list produces a valid graph. So lift just that guard, for an empty list only; an
    unknown analyst key still raises.

    The submodule stays untouched. setup.py did `from .analyst_execution import
    build_analyst_execution_plan`, so it holds its own reference and both names need rebinding.
    """
    from tradingagents.graph import analyst_execution, setup
    if getattr(analyst_execution.build_analyst_execution_plan, "_ar_allows_empty", False):
        return
    orig = analyst_execution.build_analyst_execution_plan

    def patched(selected_analysts):
        keys = list(selected_analysts)
        if not keys:
            return analyst_execution.AnalystExecutionPlan(specs=[])
        return orig(keys)

    patched._ar_allows_empty = True
    analyst_execution.build_analyst_execution_plan = patched
    setup.build_analyst_execution_plan = patched


def build_config(results_dir, memory_path):
    load_dotenv(HERE / ".env")
    if "11434" in os.environ.get("LLM_BASE_URL", ""):
        _disable_thinking_for_ollama()
    os.environ.setdefault("OPENAI_COMPATIBLE_API_KEY", "EMPTY")
    from tradingagents.default_config import build_default_config
    model = os.environ.get("LLM_MODEL", "qwen2.5:7b-instruct")
    cfg = build_default_config()
    cfg.update({
        "llm_provider": "openai_compatible",
        "backend_url": os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        "deep_think_llm": model, "quick_think_llm": model,
        "results_dir": str(results_dir), "memory_log_path": str(memory_path),
        "max_debate_rounds": 1, "max_risk_discuss_rounds": 1, "max_tool_rounds": 6,
        "temperature": 0.0, "holding_period_days": 5,
    })
    # Alpha Vantage news is premium-only on a free key; the live 4-analyst arm sets NEWS_VENDORS=yfinance
    cfg["data_vendors"] = {**cfg["data_vendors"], "news_data": os.environ.get("NEWS_VENDORS", "alpha_vantage")}
    _patch_live_data()
    _allow_no_analyst_control()
    _patch_no_double_call()
    global SNAPSHOT_STATS
    SNAPSHOT_STATS = _patch_snapshot()  # None unless SNAPSHOT=record|replay; read it after the run
    return cfg


# ---------------------------------------------------------------------------
# One call per agent turn, not two.
#
# The managers ask for structured output. When the model answers in prose instead of
# calling the schema tool, LangChain's parser returns nothing and the agent re-asks the
# SAME prompt as free text -- a second full call whose first answer was already complete
# and was thrown away. Measured on 2026-12-02: 66 Portfolio Manager calls for 33 cells,
# ~50 minutes a day, and the two answers disagree (Buy discarded, Hold used) at
# temperature 0.
#
# with_structured_output(..., include_raw=True) hands back the model's own text alongside
# the parse attempt, so the discarded answer is in hand. Keep it, and serve the agent's
# free-text retry from it instead of calling the model again.
# ---------------------------------------------------------------------------

def _prompt_key(prompt):
    import hashlib
    return hashlib.sha256(repr(prompt).encode()).hexdigest()


# id(llm) -> {prompt key: the text a failed structured call already produced}
_RAW = {}
_REUSED = {}


class _StructuredProxy:
    """A with_structured_output wrapper that keeps the raw text when the parse fails."""

    def __init__(self, inner, store):
        self._inner = inner
        self._store = store

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def invoke(self, prompt, *a, **k):
        out = self._inner.invoke(prompt, *a, **k)
        if not isinstance(out, dict):      # include_raw not honoured; behave as before
            return out
        parsed = out.get("parsed")
        if parsed is not None:
            return parsed
        text = getattr(out.get("raw"), "content", "") or ""
        if text.strip():
            # Park it under this exact prompt. The agent's fallback re-invokes the plain model
            # with the identical prompt, and the patched invoke below serves it from here.
            self._store[_prompt_key(prompt)] = text
        return None                        # the agents' "structured miss" signal


def _wrap_llm(llm):
    """Give `llm` the two overrides, by swapping in a subclass of its own class.

    Wrapping it in a proxy object is not an option: LangChain pipes the model into LCEL chains
    (`prompt | llm`), which type-checks for a Runnable and rejects anything else -- the market
    analyst's report step fails with "Expected a Runnable ... got _LLMProxy". Substituting
    __class__ for a subclass that adds no fields leaves the same object, still a Runnable, still
    the same pydantic model, with two methods overridden.
    """
    cls = type(llm)
    if getattr(cls, "_ar_no_double", False):
        return llm
    base_wso, base_invoke = cls.with_structured_output, cls.invoke

    def with_structured_output(self, schema, **kw):
        kw.pop("include_raw", None)
        try:
            inner = base_wso(self, schema, include_raw=True, **kw)
        except (NotImplementedError, AttributeError, TypeError):
            return base_wso(self, schema, **kw)
        return _StructuredProxy(inner, _RAW.setdefault(id(self), {}))

    def invoke(self, input, config=None, **kw):
        text = (_RAW.get(id(self)) or {}).pop(_prompt_key(input), None)
        if text is not None:
            from langchain_core.messages import AIMessage
            _REUSED[id(self)] = _REUSED.get(id(self), 0) + 1
            return AIMessage(content=text)
        return base_invoke(self, input, config, **kw)

    llm.__class__ = type(f"NoDoubleCall_{cls.__name__}", (cls,),
                         {"with_structured_output": with_structured_output,
                          "invoke": invoke, "_ar_no_double": True})
    return llm


def _patch_no_double_call():
    from tradingagents.llm_clients import factory
    if getattr(factory.create_tier_client, "_ar_no_double_call", False):
        return
    orig = factory.create_tier_client

    def patched(config, tier, **extra):
        client = orig(config, tier, **extra)
        get_llm = client.get_llm
        client.get_llm = lambda: _wrap_llm(get_llm())
        return client

    patched._ar_no_double_call = True
    factory.create_tier_client = patched
    # trading_graph.py imported the name directly, so rebind it there too.
    from tradingagents.graph import trading_graph
    if hasattr(trading_graph, "create_tier_client"):
        trading_graph.create_tier_client = patched


def calls_saved():
    """How many free-text retries were served from an already-paid-for answer."""
    return sum(_REUSED.values())
