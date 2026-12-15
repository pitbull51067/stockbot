# Weekly Stock Outlook Bot (free)

Every weekday morning it checks ~600 stocks, learns from prices, volume, **SEC filings, news headlines and Reddit**,
and logs predictions. **Every Monday it posts to Discord** which stocks look best for the next 5 trading days
(relative to the market), with expected %, chance to beat the market, bad-week/good-week range, a longer 20-day
view, the reasons, and any learned news patterns that are active. It grades its own past picks and shows the scoreboard.

**Research tool, not financial advice. It will be wrong often. Never risk money you can't afford to lose.**

## What it scans
- S&P 500 (auto-refreshed from Wikipedia)
- Your extras in `config.yaml` (currently IBIT, SOFI, IREN). Verify tickers on finance.yahoo.com.
- A **frozen** list of ~60 lesser-known, frequently traded mid/small caps (S&P 400/600) chosen by a screener on the
  first run (price >= $5, high average dollar volume). Stays fixed for 90 days.

## The pattern finder (news -> price reactions)
- **History from day one:** SEC EDGAR is free and has years of dated company events (earnings releases, executive
  changes, offerings, impairments, bankruptcy/delisting notices...). The first run downloads ~3 years of them.
- **Headlines** (Yahoo RSS, optional Finnhub) are logged daily, classified by type (upgrade, downgrade, lawsuit,
  earnings, guidance, M&A...), scored for tone, and checked for whether they are really about that company.
- For every event type the bot measures what stocks did afterward vs the market at **1, 5, 20 and 60 trading days**.
  A pattern is only called *validated* if it is statistically strong AND points the same way in both the older and
  newer halves of history. (With many event types, some "patterns" are flukes; this filters most of them.)
- Event features also go into the machine-learning model, so it learns reactions itself.
- If a validated negative pattern is active for a stock that looks good otherwise, it is held back to **Watch**.

## How a pick is made
1. Models learn from 3 years of daily data: momentum, volatility, RSI, relative volume, dollar volume,
   big-move-on-heavy-volume vs thin-volume, market-relative strength, plus the event features above.
2. They predict return **relative to the market** (so "everything bounces after a dip" cannot fool it), a bad-week
   (10th percentile) and good-week (90th), the chance of beating the market, and a rough 20-day view.
3. **Overconfidence check:** the last ~150 days are held out. The model's predictions are scaled by how well it
   actually did there. If it has no real skill, predictions shrink toward zero and the bot says "sit out".
4. **Invest** only if: chance to beat market >= 53%, expected >= +0.4% vs market, bad-week no worse than -8%,
   news not clearly negative, and no strong negative pattern active. Otherwise Watch/Skip.
5. Every pick is saved; a week later the bot records the result and reports hit rate, return vs market, and whether
   its stated chances came true. If picks under-deliver, it shrinks its own expectations further.

## Setup A: GitHub Actions (runs in the cloud, PC can be off)
1. Create a GitHub repo (private recommended, since the bot commits its predictions into the repo).
2. Upload everything. The scheduler file must be at `.github/workflows/stockbot.yml`
   (use "Add file -> Create new file" and type that path, then paste the contents).
3. Settings -> Secrets and variables -> Actions -> add secrets:
   - `DISCORD_WEBHOOK_URL` (required)
   - `SEC_USER_AGENT` (required, e.g. `stockbot yourname you@email.com`; SEC asks for a contact. Kept out of the files)
   - `FINNHUB_API_KEY` (optional, free at finnhub.io)
   - `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` (optional, free "script" app at reddit.com/prefs/apps)
4. Settings -> Actions -> General -> Workflow permissions -> **Read and write**.
5. Actions tab -> **stockbot** -> Run workflow -> tick "Post the weekly report now".
   The first run is the longest (SEC history download); later runs are much faster.
It then runs every weekday ~8am Eastern and posts on Mondays.

## Setup B: your own Windows PC
```
python -m pip install -r requirements.txt
python -m stockbot.main --weekly --no-post        (prints the report; no Discord)
```
Set `DISCORD_WEBHOOK_URL` and `SEC_USER_AGENT` as environment variables (or put your email in `config.yaml`).
Schedule it with Task Scheduler (see chat instructions). The PC must be on at that time.

Self-test (no internet needed): `python tests/test_smoke.py`

## Honest limits
- Free data: Yahoo is unofficial and can rate-limit or break. No real-time trades or options flow; "were many people
  trading" is estimated from relative volume and dollar volume.
- Filing/headline dates have no reliable time of day, so reactions are measured from the close of the event day.
- Reddit and logged-headline history start the day you start it, so those features only matter after a few months.
- The live scoreboard needs weeks-to-months before it means much. A 12-week backtest is noisy; a good one can be luck.
- "Week" = 5 trading days from Friday's close, but you buy at Monday's open, which can differ.
- Free-text headline sentiment (VADER) is crude. Relevance and type are keyword-based.

## Files
`config.yaml` settings/thresholds - `stockbot/main.py` orchestration - `universe.py` stock lists - `prices.py` data -
`features.py` signals - `events.py` SEC filings + headline classification + event features - `patterns.py` the pattern
finder - `model.py` models, overconfidence check, backtest - `news.py`, `social.py`, `sentiment.py` text signals -
`tracker.py` memory, scoreboard, calibration - `report.py`/`discord.py` output - `.github/workflows/stockbot.yml`.
