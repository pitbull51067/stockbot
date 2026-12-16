# Weekly Stock Outlook Bot

A research bot that scans the current S&P 500, a frozen list of active mid/small caps, and a few configured extras. It runs on weekdays and posts a ranked outlook to Discord each Monday.

The primary forecast is a **20-trading-day cross-sectional ranking**, not a promised percentage return. Stocks are ranked on expected performance relative to their sector ETF when a sector mapping is available; otherwise SPY is the fallback. The model also estimates the probability of beating that benchmark and a 10th/90th-percentile risk range.

**Research tool, not investment advice. Model ranks are uncertain. Never risk money you cannot afford to lose.**

## Changes in this version

- Historical S&P 500 membership is reconstructed by date for training labels and walk-forward tests. The bot does not use today's S&P 500 list as the historical universe.
- Sector ETF comparisons use XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV and XLY when current GICS sector data is available. If an older/delisted ticker has no sector mapping, SPY is used. The current sector map is not a complete historical point-in-time sector classification, so sector changes over time can affect historical comparisons.
- The model predicts rank percentiles for 20 and 60 trading days. Its rank score is shrunk toward neutral when the newest holdout period shows little ranking skill.
- Backtests are expanding-window walk-forward tests across several chronological periods rather than one short holdout window. Each weekly backtest observation uses that week's last completed close, matching the price data available to the Monday report. The weekly 20-day outcomes overlap, so the reported checks are not independent statistical observations.
- Price data must include the most recent fully completed NYSE session. A stale SPY close or inadequate current-universe price coverage stops the run and sends a Discord failure alert. Partial Yahoo download failures, stale tickers/sector ETFs, and SEC/news-source errors are also surfaced as Discord health warnings on scan days. Reddit has been removed.
- A paper account starts with $1,000 and is compared with $1,000 invested in SPY on the same date. It uses up to five equal 20%-of-equity slots; unused slots remain cash. Existing holdings remain while they stay among the qualified top picks; positions are sold when they leave the list and a fresh close is available. If a sale price is missing, liquidation is deferred rather than using a stale mark. When there are no qualified picks, the account otherwise moves to cash.
- Each scan's holdout score and data-health record is written to `model_runs` in SQLite. Give the paper tracker at least 2–3 months before judging it; individual weekly 20-day outcomes overlap and should not be treated as independent evidence.

## Historical S&P membership data

On first run, Stockbot downloads `sp500_components_history.csv` from [thuningxu/sp500nq100](https://github.com/thuningxu/sp500nq100) and caches it as `data/sp500_membership.csv`. The upstream file provides dated full-member snapshots beginning in 1996. Its README says the S&P series uses a curated historical base through 2026-01-14, then applies dated Wikipedia component changes forward and checks the reconstructed current list against the current components table. It is a community-maintained reconstruction, not a direct official S&P data feed; review the upstream repository and its reuse terms before redistributing the data. The bot keeps the cache in the repo so later scheduled runs do not depend on a fresh download. Historical symbols that Yahoo Finance no longer serves may still be absent from the price panel, and historical sector metadata for removed firms is incomplete; missing sector mappings fall back to SPY.

## Setup A: GitHub Actions

1. Keep the repository public or private according to your privacy preference. Public repositories expose code, prediction history, and committed database state to everyone.
2. In **Settings → Secrets and variables → Actions**, configure:
   - `DISCORD_WEBHOOK_URL` — required for Discord posts.
   - `SEC_USER_AGENT` — required for SEC EDGAR requests, for example `stockbot Patrick you@example.com`.
   - `FINNHUB_API_KEY` — optional; Yahoo Finance RSS remains the default headline source.
   - `DISCORD_STATUS_WEBHOOK_URL` — optional; where the one-line status of each non-Monday run goes. Without it, it goes to `DISCORD_WEBHOOK_URL`.
3. In **Settings → Actions → General → Workflow permissions**, select **Read and write permissions** so the workflow can commit the database and membership cache.
4. Run **Actions → stockbot → Run workflow**. Tick **Post the weekly report now** to test a report immediately.
5. The scheduled job runs at 22:40 UTC on weekdays (5:40 p.m. EST / 6:40 p.m. EDT), after the market closes. It posts the weekly outlook on Monday evenings and a one-line status on other weekdays.

The workflow no longer reads Reddit credentials. Delete `REDDIT_CLIENT_ID` and `REDDIT_CLIENT_SECRET` from repository Actions secrets. If those credentials were ever published or exposed, revoke them in Reddit as well.

Standard GitHub-hosted runners in public repositories do not use the account's included Actions minutes. Private repositories use the included compute allowance for the account plan, with additional usage potentially billed. Check the current Actions billing page before switching visibility: <https://docs.github.com/en/billing/concepts/product-billing/github-actions>.

## Setup B: local Windows/macOS/Linux

```bash
python -m pip install -r requirements.txt
python tests/test_smoke.py
```

For a live local scan that does not post to Discord, use `python -m stockbot.main --no-post`. This still downloads live sources and writes to SQLite; it is not a dry run. Add `--weekly` only when you intentionally want to create/update the weekly paper-account record. Set `DISCORD_WEBHOOK_URL`, `SEC_USER_AGENT`, and optionally `FINNHUB_API_KEY` as environment variables. The historical membership file will be downloaded on first run if it is not already in `data/`.

## Self-test

```bash
python tests/test_smoke.py
```

The smoke test uses synthetic prices and synthetic point-in-time membership; it does not download market data or send Discord messages.

## Main files

- `config.yaml` — forecast horizon, thresholds, data paths, paper-account settings.
- `stockbot/main.py` — orchestration and failure alerts.
- `stockbot/universe.py` — current universe, historical S&P snapshots, sector lookup.
- `stockbot/prices.py` — Yahoo price downloads and latest-session validation.
- `stockbot/features.py` — technical features and point-in-time sector-relative labels.
- `stockbot/model.py` — rank models, held-out skill check and walk-forward tests.
- `stockbot/tracker.py` / `stockbot/db.py` — prediction grading and model-run history.
- `stockbot/portfolio.py` — $1,000 paper account and SPY comparison.
- `stockbot/events.py` / `stockbot/news.py` / `stockbot/patterns.py` — SEC filings, headlines and learned event patterns.
- `.github/workflows/stockbot.yml` — weekday schedule and persisted state.
