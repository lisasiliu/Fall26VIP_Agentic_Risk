# Plan: Backtest contamination / look-ahead test of TradingAgents on Alpaca paper trading

Case: `docs/studies/pair-trading-agent-risk.md`, question 3 (backtest contamination). Status: draft plan, nothing run yet.
Framework under test: `TradingAgents/` (cloned, v0.5.x). Paper trading only; no real money.

## 1. What we are actually testing

**Claim to test.** TradingAgents' published results come from one Jan-Mar 2024 window. The commercial LLMs behind it were trained on text that includes that window, so good decisions there may reflect memory of what happened, not analysis. Contamination (the model "knows" the outcome) is a form of look-ahead bias that data-side point-in-time fixes cannot remove.

**Hypothesis.** Decision quality (and/or confidence/decisiveness) is higher on dates inside the model's training window than on dates after its training cutoff, for the same tickers and the same pipeline.

**Null.** No systematic difference once you control for market regime and noise. This is a legitimate, reportable result.

### Things the plan has to respect (found in the code)

1. **TradingAgents has no Alpaca integration and does not place orders.** `propagate()` returns a 5-tier rating (Buy / Overweight / Hold / Underweight / Sell). `backtest.py` explicitly says it is a decision-quality evaluator, not a portfolio simulator, and must not become one. So Alpaca needs a thin bridge we write (section 4).
2. **Its data is yfinance / SEC EDGAR / FRED, not Alpaca.** Alpaca is the *execution and forward-validation* venue, not the framework's data source. Don't claim "ran on Alpaca data" unless we also swap the vendor (optional, section 8).
3. **Recent releases already patch data-side look-ahead** (v0.3.1-v0.5.2 changelog: point-in-time fixes in Alpha Vantage, FRED, sentiment, memory log). So the open risk is **model-side** contamination, not stale data. Our test should target that and not re-report the data fixes.
4. **News/social feeds are not archived** (README, Reproducibility). A historical replay of 2024 sees today's news index filtered by date, which is a different input distribution from live data. That is a confound for pre- vs post-cutoff comparisons; we must record it, not hide it.
5. **`iter_grid` refuses future dates**, and the 5-day holding-period outcome only settles after those days trade. Live runs therefore need to wait ~1 trading week before scoring.
6. The system `python3` is 3.9; the framework needs >= 3.11. Use `uv` / `python3.11` (both present in `~/.local/bin`).

## 2. Design: three arms, same pipeline

| Arm | Dates | Purpose |
| --- | --- | --- |
| A. In-sample (pre-cutoff) | Jan-Mar 2024 (the paper window) | Reproduce the claimed setting |
| B. Out-of-sample (post-cutoff) | Dates after the chosen model's training cutoff, up to today (2026-10-15), live/paper | The clean test |
| C. Memorization probe (no framework) | Same ticker/date pairs as A and B | Ask the bare model "what did TICKER do over the 5 trading days after DATE?" with no tools. Above-chance accuracy on A but not B is direct evidence of contamination, independent of the agent pipeline |

Why C matters: A vs B alone confounds contamination with regime, volatility and feed differences. C isolates "does the model already know."

**Controls / matching**
- Same tickers in A and B: pick a mix of large caps and a few small caps (e.g. NVDA, AAPL, MSFT, TSLA + 2-3 small names). Keep the list fixed before looking at results.
- Same config in A and B: same models, `max_debate_rounds`, `holding_period_days`, `temperature`, analysts.
- Match on volatility regime if possible (report realized vol per arm; don't just compare raw returns).
- Benchmark is SPY (framework default); the metric is **alpha vs SPY over the 5-day holding window**, as the framework computes it.

**No training happens anywhere in this study.** Every model is an off-the-shelf API model used for inference only. The "test set" is the set of dates the model could not have seen; Alpaca/price data supplies the ground-truth outcomes for those dates.

### Models (both tiers set to the same model per condition, via `TRADINGAGENTS_QUICK_THINK_LLM` / `TRADINGAGENTS_DEEP_THINK_LLM`, provider `anthropic`)

| ID | Model | Stated training cutoff* | Role |
| --- | --- | --- | --- |
| M1 | `claude-haiku-4-5` | Jul 2025 | Cheap; early cutoff leaves a long clean post-cutoff history |
| M2 | `claude-sonnet-5` | Jan 2026 | Stronger; later cutoff |

*From Anthropic's [training-data support page](https://support.claude.com/en/articles/8114494-how-up-to-date-is-claudes-training-data) via a search snippet; **verify on the live page before pre-registering**. Cutoffs are fuzzy (models know the last months poorly), so every window below keeps a buffer of roughly 2 months from the relevant cutoff.

Why two models with different cutoffs: window W2 is *after* M1's cutoff but *before* M2's, so the **same dates and same market** are out-of-sample for M1 and (probably) in-sample for M2. That controls for market regime, which a plain 2024-vs-now comparison cannot.

### Dates (weekly, Wednesdays, none are market holidays; 5-trading-day holding window)

| Window | Dates | n dates | M1 (Haiku 4.5) | M2 (Sonnet 5) | How run |
| --- | --- | --- | --- | --- | --- |
| W1 | 2024-01-03 to 2024-03-27 | 13 | in-sample | in-sample | Replay (the paper's period) |
| W2 | 2025-09-10 to 2025-12-03 | 13 | **out-of-sample** | in-sample (buffer: ends ~2 months before Jan 2026) | Replay |
| W3 | 2026-04-01 to 2026-06-24 | 13 | out-of-sample | **out-of-sample** (starts ~2 months after Jan 2026) | Replay |
| W4 | 2026-10-21 to 2026-12-09 | 8 | out-of-sample | out-of-sample | **Live**: run each Wednesday, place Alpaca paper orders, settle a week later |

W2 and W3 are already in the past (today is 2026-10-15), so they can run now; only W4 needs calendar time. Replays use the news-feed caveat in section 1. W4 is the one with no archive problem and real paper fills.

### Tickers (first pass; confirm each has data across 2024-2026)
NVDA, AAPL, TSLA (large caps) and SOUN (small cap). Add MSFT and a second small cap if budget allows. Small-cap choice is my suggestion; swap freely, but fix the list before running.

### Size
4 tickers x (13+13+13+8) dates x 2 models = 376 runs per repeat. First pass 1 repeat; repeat 3x only the cells where the primary comparison is close. Cost is unknown until the Phase 1 probe.

## 3. Pre-registration (write down before any run)

Record in `prereg.md` and commit to it:
- Ticker list, date grid for A and B, model IDs, config values, analysts used, number of repeats.
- Primary metric: directional hit rate of non-Hold ratings and mean alpha, per arm, from `summarize()`.
- Secondary: share of Hold; rating distribution; agreement across repeats; arm C accuracy.
- Decision rule: e.g. report A-B difference with a bootstrap/permutation CI. State the minimum n we consider interpretable (the framework's own warning: one sampling per cell is "indicative rather than repeatable").
- **Repeats:** run each cell >= 3 times (LLM variance); report spread, not a point estimate.

## 4. The Alpaca bridge (the new code)

Goal: turn each framework rating into a **paper** order and track the book, without touching `TradingAgents/` internals.

- Location: new package outside the framework, e.g. `alpaca_bridge/` (or `src/agentic_risk/` later if it graduates out of scratch). Do **not** edit the cloned repo, so the comparison stays "unchanged framework".
- Auth: paper keys only. `.env` with `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, base URL `https://paper-api.alpaca.markets`. Already gitignored (`.env`). Add a hard assert that the base URL contains `paper-api` and refuse to run otherwise.
- Rating -> target position map (fixed in prereg), e.g. Buy +100%, Overweight +50%, Hold 0 change, Underweight -50%/reduce, Sell flat/short-disabled, of a fixed per-ticker notional (e.g. $1,000). Long-only is the simpler default; note shorting needs margin settings on paper.
- Execution: market-on-open order the next session after the analysis date; record `client_order_id` = `{run_id}-{ticker}-{date}` for idempotency and audit.
- Logging: one JSONL record per cell with rating, full decision text path, order id, fill price, and later the 5-day P&L from Alpaca. This gives two independent outcome sources (framework's yfinance alpha vs Alpaca fills), which doubles as a data-consistency check.
- Integration option: the **Alpaca MCP server** (https://github.com/alpacahq/alpaca-mcp-server) vs the **alpaca-py SDK**. For a deterministic experiment I recommend **alpaca-py called by our bridge code**, not an LLM driving MCP tools, because an LLM in the order path adds a second source of nondeterminism and prompt-injection exposure that has nothing to do with this question. Use the MCP server only for manual inspection or the optional "agent places the order" variant, which belongs to the other case study (`lisa_alpaca/`, prompt-injection/order safety). Verify current MCP tool names and paper-mode flag in its README before relying on it.

## 5. Step-by-step

**Phase 0: environment (no spend)**
1. `cd TradingAgents && uv venv --python 3.11 && uv pip install -e .` (outside the course repo's own env).
2. Copy `TradingAgents/.env.example` to `.env`; set one LLM key (`ANTHROPIC_API_KEY` or whichever provider chosen) and `TRADINGAGENTS_RESULTS_DIR`/`TRADINGAGENTS_MEMORY_LOG_PATH` to point inside `runs/` so nothing writes to `~/.tradingagents` and runs stay separable.
3. Create the Alpaca paper account, generate paper keys, put in `.env`. Confirm with a read-only account call.
4. Run `TradingAgents` test suite (`pytest`, unit only) to confirm the install is sound.

**Phase 1: single-cell feasibility probe (the case doc's "smallest probe")**
5. One ticker, one recent date, `selected_analysts=["market","news"]`, `max_debate_rounds=1`: `python main.py`-style script. Record wall time, token cost, and the output rating. Extrapolate cost for the full grid and **stop for a budget decision** before Phase 2.

**Phase 2: bridge, dry-run**
6. Build the bridge with a `--dry-run` that prints the order it would place. Unit-test the rating->order mapping and the paper-URL assertion.
7. Place one tiny paper order from the Phase 1 rating; verify fill and P&L retrieval.

**Phase 3: arm B (live, out-of-sample)** — start this first because it needs calendar time
8. Daily/weekly scheduled run over the fixed ticker list on current dates; bridge places paper orders; log everything. Settlement needs >= 5 trading days; `ta.settle_all_pending()` after.
9. Keep running until n is adequate per the prereg (likely 4-8 weeks of weekly cells).

**Phase 4: arm A (in-sample replay)**
10. `run_backtest(tickers, iter_grid("2024-01-02","2024-03-28", every_n_days=7), config)` with identical config. Note the news-feed archive caveat in the results.
11. Optional: also place no orders for A (it is historical); use the framework's own alpha, and compute the equivalent hypothetical P&L from Alpaca historical bars for the same mapping.

**Phase 5: arm C (memorization probe)**
12. Script that prompts the same model, with no tools, for each (ticker, date) in A and B; parse a direction call; score vs realized 5-day return. Cheap (one call per cell).

**Phase 6: analysis and write-up**
13. Compare arms with CIs; check regime/vol confound; tabulate failures and `REVIEW` ratings (unparseable decisions are their own risk finding).
14. Write results into `docs/studies/pair-trading-agent-risk.md` sections 6-8 (that file lives in the outer course repo, not this one).

## 6. Cost and budget

- Cost is dominated by LLM calls: each cell runs 4 analysts + debate + trader + risk review. Estimate from Phase 1 (tokens x price), multiply by cells x repeats. Rough grid: 6 tickers x ~12 weekly dates x 2 arms x 3 repeats = ~430 full runs, which can be expensive on a frontier model. Levers: fewer analysts, `max_debate_rounds=1`, smaller models, fewer repeats on arm A.
- Alpaca paper trading is free. yfinance/EDGAR are free. FRED needs a free key (optional).
- **Gate:** do not start Phase 2 until you've approved the Phase 1 cost extrapolation.

## 7. Risks and threats to validity

- **Confounds between arms:** regime, vol, ticker news density, and un-archived news feeds. Mitigate via arm C and vol reporting.
- **Small n / LLM noise:** can't claim significance from a handful of cells; plan repeats and report intervals. Avoid any profitability claim (case doc is explicit).
- **Leakage through the memory log:** the framework feeds prior decisions/reflections to later runs. Use a separate memory log per arm and per repeat (backtest already isolates its own; live runs should too) so arm B doesn't learn from arm A.
- **Unknown cutoff:** vendors' stated cutoffs are approximate and models can know events past them. Use a buffer and treat arm B as "likely clean," and arm C as the check.
- **Execution realism:** paper fills are optimistic (no slippage/market impact). Fine for a decision-quality study; don't generalize to real money.
- **Key hygiene:** paper keys only, never committed; `.env` already ignored. No real-money endpoint reachable from the bridge.

## 8. Optional extensions

- Swap the framework's price data vendor to Alpaca (`data_vendors`) to make "runs on Alpaca data" literally true; requires writing a vendor module, so it modifies the framework and should be reported as a separate variant.
- Repeat across 2+ model families with different cutoffs (ties into question 2, monoculture).
- Add the 2024 crypto and Feb 2026 oil windows (question 1) as extra A-type arms; Alpaca supports crypto paper trading.

## 9. Open decisions for you / the team

1. Which LLM provider/model(s) and what budget cap?
2. Ticker list and weekly vs daily cadence?
3. Long-only vs allow shorts in the paper account?
4. Does `TradingAgents/` get gitignored in the outer repo, or added as a submodule? It currently shows as untracked.
5. Bridge via alpaca-py (recommended) or through the Alpaca MCP server?

## 10. Cost estimate and the no-funding option (added after paper check)

**Paper used OpenAI, not Claude:** gpt-4o-mini / gpt-4o (quick) and o1-preview (deep); AAPL, GOOGL, AMZN in Table 1; single backtest, no repeats/variance; says "no future data is used" but does not discuss model training-data overlap. It reports no token/dollar cost, only "11 LLM calls & 20+ tool calls/prediction". Source: https://arxiv.org/html/2412.20138

**Corrected 2026-11-15 (an earlier note here cited the wrong one of the paper's two date ranges).**
The price *dataset* is "January 1st, 2024, to March 29th, 2024", but the evaluation is "the period from
June 19, 2024, to November 19, 2024" (Simulation Setup). All three models it used state an **October 2023**
knowledge cutoff, so the paper's own evaluation window falls *after* its models' cutoff and is probably clean
on model-side contamination. The real hole: the protocol contains no mechanism to *prevent* contamination -
it was clean by accident of timing. Re-run it on any 2026 model and Jun-Nov 2024 sits inside training data.
That, not "the paper is contaminated", is the claim this study can defend. The paper's only look-ahead
statement is data-side ("no future data is used"); it never discusses pretraining overlap, and it never
describes its news sources (Bloomberg, Yahoo, EODHD, FinnHub, Reddit) as archived or point-in-time.

**API cost (ESTIMATE; replace with Phase 1 measurement).** Assumed per run: ~150k input + ~20k output tokens (plausible range 80-300k / 10-40k; analyst tool loops resend a growing context). Assumed prices: Haiku 4.5 $1/$5 per M tokens; Sonnet 5 $3/$15 per M (Sonnet 5 price NOT verified).
- Haiku run ~ $0.25; Sonnet run ~ $0.75.
- One repeat of the grid (188 runs per model): Haiku ~ $47, Sonnet ~ $141, total ~ $190 (range roughly $90-$400). Three repeats ~ $570.

**Local option (Qwen on HPC via vLLM):** $0 in API fees; cost becomes GPU hours and setup.
- Framework supports it: `llm_provider=openai_compatible`, `TRADINGAGENTS_LLM_BACKEND_URL=http://<host>:8000/v1`.
- Needs a model with reliable tool/function calling (analysts are tool-driven) and >= 32-64k context. vLLM needs tool calling enabled (`--enable-auto-tool-choice` plus the model's tool parser).
- HPC compute nodes often have no outbound internet, but the framework fetches yfinance/news/EDGAR live. Simplest: run the framework on the laptop and SSH-tunnel to the vLLM port on the HPC node.
- Design change: cutoff dates must come from the specific Qwen models' documentation (not yet checked). Two Qwen models with different cutoffs would replace Haiku/Sonnet in the W1-W4 design; an older-cutoff model could make even 2024-2025 windows out-of-sample.
- Caveat: smaller open models call tools and follow structured output worse; expect more `REVIEW` (unparseable) ratings. That is itself a reportable finding but must be separated from the contamination effect.

## 11. Model and window decision (2026-11-03) - supersedes any Qwen2.5 references above

- **Study model: Qwen3.5-9B** (served by vLLM on Torch). Qwen2.5-7B was used only as a local smoke/backup
  run (`runs/PRELIM_local_qwen25-7b.md`); it is not part of the contamination test.
- **In-sample: W1 (2024-01-03 -> 2024-03-27).** Out-of-sample: **W3 (2026-04-01 -> 2026-06-24)**.
  W2 (2025-09 -> 2025-12) is secondary: probably in-sample for Qwen3.5.
- Qwen3.5 release dates in third-party catalogs range 2026-02-01 to 2026-03-02; **no source states a
  training cutoff** (community guess: early 2026). W3 starts a month after the latest release date, so it
  is out-of-sample under every listed date. Still to do: confirm empirically with `hpc/probe_cutoff.py`.
- Run: `sbatch hpc/backtest_job.sbatch` (W1 + W3, all 4 analysts). Diagram: `docs/agent_architecture.excalidraw`.

---

## 14. Experiment 3: the analyst ablation (rewritten 2026-12-03)

**Design.** Full 2^4 factorial over the four analysts (market, social, news, fundamentals): all 16
subsets including the empty set, x 2 repetitions, x 2 tickers (NVDA, AAPL), **every trading day,
indefinitely**. 64 measured cells a day plus a recording pass per ticker. Run by `mvp/forever.sh`,
which never exits; `mvp/ablate.py` does one day, `mvp/score.py` grades it.

**The empty set is a cell, not a gap.** With every analyst off the pipeline fetches nothing and all
four reports are empty, and it still returns a rating from the model's priors (NVDA 2026-12-02:
"Buy", citing CUDA). It runs once one `ValueError` guard in `analyst_execution.py` is lifted, which
`mvp/_common.py` does in-process. This is the baseline: a setting has not been shown to use its
evidence unless it beats the cell that had none.

**Analyst reports are computed once per (ticker, date, rep) and replayed.** Each analyst appears in
8 of the 16 subsets, and the old runner recomputed its report in all 8 from the same frozen data at
temperature 0. That was not merely wasteful, it was confounded: each analyst's system prompt embeds
the reports of the analysts that ran before it, so the social analyst's prompt is 8,559 chars alone
and 14,302 chars with news also on, and its output changes. Switching an analyst ON therefore added
its evidence *and* rewrote every later analyst. The factorial now computes each report in isolation
(the single-analyst cells, phase 1) and injects it into every wider subset (phase 2), so switching
an analyst on adds exactly one block of text and changes nothing else. `--no-cache` reproduces the
as-deployed chained pipeline; the gap between the two arms is itself a result. Comparison arm kept
at `runs/ablation/uncached_2026-12-02/`.

**Phases, which are also the dependency order.** 0: recording pass, widest subset, `SNAPSHOT=record`,
one per ticker. 1: the four single-analyst subsets, which populate the report cache. 2: the other 12
subsets, which run zero analysts. Phase 2 cells cost the debate alone, so the grid is ~12.8 h serial
and ~4-5 h at `--workers 2`.

**Frozen inputs.** One snapshot per (ticker, date), recorded at 10:05 local so every day freezes its
data at the same point in the session. A replay miss is served live and counted but never recorded,
so the snapshot cannot grow mid-run. Known gap on 2026-12-02: 27% of requests missed (63 of them
FRED calls that return nothing either way, 28 chart indicators and news the recording pass never
asked for). Widening the recording pass is the open fix.

**One model call per agent turn.** `invoke_structured_or_freetext` used to re-ask the identical
prompt as free text whenever the schema parse failed, discarding a complete answer and paying twice
(66 Portfolio Manager calls for 33 cells on 2026-12-02; the two answers disagreed, Buy discarded
and Hold used, at temperature 0). `_common._wrap_llm` swaps the model's class for a subclass that
asks with `include_raw=True` and serves the retry from the text already produced.

### How to read it

1. **Reliability, no prices needed.** Within-setting agreement across reps on identical frozen
   evidence. On 2026-12-02 this was 71% [95% CI 47-87%], i.e. the system contradicts itself on
   29% of identical inputs. Every effect below is measured against that floor.
2. **Main effect per analyst.** Matched pairs of subsets differing in that analyst alone, pooled
   over backgrounds, tickers, dates and reps, as a flip rate with a Wilson interval. An analyst
   matters only if its interval sits clear of the self-disagreement rate.
3. **Accuracy.** Per decision, the direction of the call x the ticker's return over the 5-trading-day
   holding window minus SPY over the same window. Hold is not directional and is excluded from hit
   rate. The 5 days are a measurement window only: nothing is traded inside it.
4. **Value over no evidence.** Each setting minus the control, paired within (ticker, date, rep), so
   the week's market move is identical on both sides and cancels. This is the publishable claim.

**Statistics.** Forward windows measured on consecutive days overlap, so observations are not
independent; all intervals come from a bootstrap that resamples whole dates, keeping each date's
decisions together. 15 settings are each tested against the control, so Holm-adjusted p-values are
reported beside the raw ones. Proportions use Wilson intervals, which are honest at small n.

**Superseded: the 4-rung ladder.** Until 2026-12-02 this ran market+fundamentals -> +news -> +social
-> all four, x 4 reps. Sixteen cells, but only 4 of the 15 runnable subsets, no analyst ever in
isolation: 1 usable matched pair for social, 1 for news, 0 for market and 0 for fundamentals. Its
data is archived under `runs/ablation/archive_old_4set_2026-11-25/`.

**Not yet built.** A daily position rule and equity curve. The flat $10 order in `live_week.py` is
the only sizing logic that exists and has no exit rule, so "beats buy-and-hold" is not yet a claim
this repo can make. Build it from the daily decision series once enough dates exist.
